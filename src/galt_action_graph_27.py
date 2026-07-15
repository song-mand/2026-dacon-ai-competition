"""Experiment 27: GaLT-lite action graph residual over experiment 21.

This model keeps experiment 21 as an immutable base predictor and learns only
a small residual from three complementary views:

* a current_prompt-only embedding from the already packaged mDeBERTa encoder,
* a fold-local directed graph of action transitions,
* a Transformer over previous actions and their result statuses.

The auxiliary Masked Last Action (MLA) objective prevents the history branch
from becoming a decorative feature.  Every validation graph is constructed
only from that fold's training rows, including the history->target edge.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
from safetensors.torch import load_file, save_file
from sklearn.metrics import f1_score
from torch import nn

from attention_residual_21 import (
    apply_active_bias,
    ensemble_logits as attention_ensemble_logits,
    evaluation_summary,
    extract_features as extract_attention_features,
    fixed_macro_f1,
    fold_splits,
    load_training_rows,
    print_summary,
    tune_bias,
    validate_cache as validate_attention_cache,
)
from mdeberta_06_multimodal import (
    ACTIONS,
    ACTION_TO_LABEL,
    class_weights,
    current_prompt,
    load_artifact,
    load_jsonl,
    previous_actions,
    safe_dict,
    safe_list,
)
from mdeberta_11_cached_reuse import ids_digest


PAD_ACTION = 0
MASK_ACTION = len(ACTIONS) + 1
STATUS_PAD = 0
STATUS_SUCCESS = 1
STATUS_FAILURE = 2
STATUS_NEUTRAL = 3


def action_id(name: str) -> int:
    label = ACTION_TO_LABEL.get(name)
    return 0 if label is None else int(label) + 1


def result_status(event: dict[str, Any]) -> int:
    text = str(event.get("result_summary", "") or "").lower()
    failure_markers = (
        "failed", "failure", "error", "exception", "traceback", "not found",
        "missing", "timed out", "timeout", "\uc2e4\ud328", "\uc624\ub958", "\uc5d0\ub7ec", "\uc5c6\uc74c",
    )
    success_markers = (
        "completed", "passed", "success", "saved", "created", "updated",
        "finished", "\uc644\ub8cc", "\uc131\uacf5", "\uc800\uc7a5", "\uc0dd\uc131", "\uc218\uc815",
    )
    if any(marker in text for marker in failure_markers):
        return STATUS_FAILURE
    if any(marker in text for marker in success_markers):
        return STATUS_SUCCESS
    return STATUS_NEUTRAL


def history_arrays(
    samples: list[dict[str, Any]], max_actions: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    actions = np.zeros((len(samples), max_actions), dtype=np.int16)
    statuses = np.zeros((len(samples), max_actions), dtype=np.int8)
    mask = np.zeros((len(samples), max_actions), dtype=np.bool_)
    for row, sample in enumerate(samples):
        events = [
            event
            for event in safe_list(sample.get("history"))
            if isinstance(event, dict) and event.get("role") == "assistant_action"
        ][-max_actions:]
        for column, event in enumerate(events):
            actions[row, column] = action_id(str(event.get("name", "")))
            statuses[row, column] = result_status(event)
            mask[row, column] = actions[row, column] != PAD_ACTION
    return (
        torch.from_numpy(actions),
        torch.from_numpy(statuses),
        torch.from_numpy(mask),
    )


def raw_meta_features(samples: list[dict[str, Any]]) -> torch.Tensor:
    rows: list[list[float]] = []
    for sample in samples:
        meta = safe_dict(sample.get("session_meta"))
        workspace = safe_dict(meta.get("workspace"))
        history = safe_list(sample.get("history"))
        actions = previous_actions(sample)
        ci = str(workspace.get("last_ci_status", "none"))
        prompt = current_prompt(sample)
        rows.append(
            [
                math.log1p(max(0.0, float(meta.get("turn_index", 0) or 0))),
                math.log1p(max(0.0, float(meta.get("budget_tokens_remaining", 0) or 0))),
                math.log1p(max(0.0, float(meta.get("elapsed_session_sec", 0) or 0))),
                math.log1p(max(0.0, float(workspace.get("loc", 0) or 0))),
                math.log1p(len(safe_list(workspace.get("open_files")))),
                math.log1p(len(history)),
                math.log1p(len(actions)),
                math.log1p(len(prompt)),
                float(workspace.get("git_dirty") is True),
                float(ci == "passed"),
                float(ci == "failed"),
            ]
        )
    return torch.tensor(rows, dtype=torch.float32)


@torch.no_grad()
def extract_current_embeddings(
    samples: list[dict[str, Any]],
    base_model_dir: Path,
    batch_size: int,
    max_length: int,
) -> torch.Tensor:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, _ = load_artifact(base_model_dir, device)
    encoder = model.encoder.eval()
    prompts = [current_prompt(sample) for sample in samples]
    chunks: list[torch.Tensor] = []
    started = time.monotonic()
    for start in range(0, len(prompts), batch_size):
        batch_prompts = prompts[start : start + batch_size]
        encoded = tokenizer(
            batch_prompts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        encoded = {name: value.to(device) for name, value in encoded.items()}
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=device.type == "cuda",
        ):
            hidden = encoder(**encoded).last_hidden_state[:, 0]
        chunks.append(hidden.float().cpu().to(torch.float16))
        step = start // batch_size + 1
        total = math.ceil(len(prompts) / batch_size)
        if step % 250 == 0 or step == total:
            elapsed = time.monotonic() - started
            eta = elapsed / step * (total - step)
            print(
                f"current_embedding_step={step}/{total} rows="
                f"{min(len(prompts), start+len(batch_prompts)):,}/{len(prompts):,} "
                f"elapsed_min={elapsed/60:.1f} eta_min={eta/60:.1f}"
            )
    del model, encoder
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return torch.cat(chunks).contiguous()


def write_current_cache(
    samples: list[dict[str, Any]], embeddings: torch.Tensor, args: argparse.Namespace
) -> None:
    args.current_cache_path.parent.mkdir(parents=True, exist_ok=True)
    save_file({"current": embeddings}, args.current_cache_path)
    metadata = {
        "schema_version": 1,
        "rows": len(samples),
        "ids_sha256": ids_digest(samples),
        "embedding_dim": int(embeddings.shape[1]),
        "max_length": args.current_max_length,
        "base_model_dir": str(args.base_model_dir),
    }
    args.current_cache_path.with_suffix(".json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"current_cache_saved={args.current_cache_path} size_mb="
        f"{args.current_cache_path.stat().st_size/(1024*1024):.1f}"
    )


def validate_current_cache(
    samples: list[dict[str, Any]], path: Path, expected_max_length: int
) -> dict[str, Any]:
    metadata_path = path.with_suffix(".json")
    if not path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError(f"Missing experiment-27 current cache: {path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if int(metadata.get("rows", -1)) != len(samples):
        raise ValueError("Experiment-27 current cache row count mismatch")
    if metadata.get("ids_sha256") != ids_digest(samples):
        raise ValueError("Experiment-27 current cache id order mismatch")
    if int(metadata.get("max_length", -1)) != expected_max_length:
        raise ValueError("Experiment-27 current cache max_length mismatch")
    return metadata


def reconstruct_attention_oof(
    samples: list[dict[str, Any]],
    labels: np.ndarray,
    groups: np.ndarray,
    cache_path: Path,
    artifact_path: Path,
    folds: int,
    seed: int,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
    metadata = validate_attention_cache(samples, cache_path)
    cached = load_file(cache_path, device="cpu")
    artifact = joblib.load(artifact_path)
    if tuple(artifact.get("actions", ())) != ACTIONS:
        raise ValueError("Experiment-21 action order mismatch")
    if len(artifact.get("model_states", [])) != folds:
        raise ValueError("Experiment-21 fold count mismatch")
    from attention_residual_21 import predict_adapter, restore_model

    fold_ids, splits = fold_splits(labels, groups, folds, seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    features = {
        "fusion": cached["fusion"].to(device),
        "events": cached["events"].to(device),
        "event_roles": cached["event_roles"].to(device),
        "event_mask": cached["event_mask"].to(device),
        "base_logits": cached["base_logits"].to(device),
    }
    oof = np.zeros((len(samples), len(ACTIONS)), dtype=np.float32)
    for fold, (_, valid_rows) in enumerate(splits):
        model = restore_model(
            artifact["model_states"][fold], artifact["settings"]
        ).to(device).eval()
        logits, _ = predict_adapter(model, features, valid_rows, batch_size)
        oof[valid_rows] = logits
        del model
    base_logits = cached["base_logits"].float().numpy()
    oof = apply_active_bias(
        oof,
        base_logits,
        np.asarray(artifact["class_bias"], dtype=np.float32),
        tuple(artifact["settings"]["protected_indices"]),
    )
    print(
        f"attention21_oof_reconstructed rows={len(samples):,} "
        f"macro_f1={fixed_macro_f1(labels, oof.argmax(axis=1)):.6f} "
        f"fusion_dim={metadata['fusion_dim']}"
    )
    return oof, fold_ids, splits


def print_domain_audit(
    samples: list[dict[str, Any]], labels: np.ndarray, logits: np.ndarray
) -> None:
    predictions = logits.argmax(axis=1)
    domains: dict[str, list[int]] = {}
    for index, sample in enumerate(samples):
        sample_id = str(sample.get("id", ""))
        source = sample_id.split("_", maxsplit=2)[1] if "_" in sample_id else "other"
        meta = safe_dict(sample.get("session_meta"))
        language = str(meta.get("language_pref", "unknown"))
        turn = int(meta.get("turn_index", 0) or 0)
        turn_bucket = "0-2" if turn <= 2 else "3-5" if turn <= 5 else "6-8" if turn <= 8 else "9+"
        history_count = len(previous_actions(sample))
        history_bucket = "0" if history_count == 0 else "1-2" if history_count <= 2 else "3-4" if history_count <= 4 else "5+"
        for key in (
            f"source={source}", f"language={language}",
            f"turn={turn_bucket}", f"actions={history_bucket}",
        ):
            domains.setdefault(key, []).append(index)
    print("attention21_domain_audit:")
    for key in sorted(domains):
        rows = np.asarray(domains[key], dtype=np.int64)
        if len(rows) < 50:
            continue
        score = fixed_macro_f1(labels[rows], predictions[rows])
        accuracy = float((labels[rows] == predictions[rows]).mean())
        print(f"  {key:20s} rows={len(rows):6,d} macro_f1={score:.6f} accuracy={accuracy:.6f}")


def build_transition_adjacency(
    action_sequences: torch.Tensor,
    action_mask: torch.Tensor,
    labels: np.ndarray,
    train_rows: np.ndarray,
    smoothing: float,
) -> torch.Tensor:
    counts = np.full((len(ACTIONS), len(ACTIONS)), smoothing, dtype=np.float64)
    sequences = action_sequences.numpy()
    masks = action_mask.numpy()
    for row in train_rows:
        sequence = sequences[row][masks[row]].astype(np.int64) - 1
        for source, target in zip(sequence[:-1], sequence[1:]):
            counts[source, target] += 1.0
        if len(sequence):
            counts[sequence[-1], labels[row]] += 1.0
    counts += np.eye(len(ACTIONS), dtype=np.float64)
    outgoing = counts / counts.sum(axis=1, keepdims=True)
    return torch.from_numpy(outgoing.astype(np.float32))


class GaLTResidual(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        meta_dim: int,
        hidden_dim: int,
        max_actions: int,
        dropout: float,
        adjacency: torch.Tensor,
        protected_indices: tuple[int, ...],
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.max_actions = max_actions
        self.protected_indices = protected_indices
        self.register_buffer("adjacency", adjacency.float().contiguous())
        self.node_embedding = nn.Parameter(torch.empty(len(ACTIONS), hidden_dim))
        nn.init.normal_(self.node_embedding, std=0.03)
        self.graph_self_1 = nn.Linear(hidden_dim, hidden_dim)
        self.graph_out_1 = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.graph_in_1 = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.graph_norm_1 = nn.LayerNorm(hidden_dim)
        self.graph_self_2 = nn.Linear(hidden_dim, hidden_dim)
        self.graph_out_2 = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.graph_in_2 = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.graph_norm_2 = nn.LayerNorm(hidden_dim)
        self.mask_embedding = nn.Parameter(torch.empty(hidden_dim))
        nn.init.normal_(self.mask_embedding, std=0.03)
        self.status_embedding = nn.Embedding(4, hidden_dim, padding_idx=0)
        self.position_embedding = nn.Embedding(max_actions, hidden_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=4,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.sequence_encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.current_projection = nn.Sequential(
            nn.LayerNorm(embedding_dim),
            nn.Linear(embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.cross_attention = nn.MultiheadAttention(
            hidden_dim, num_heads=4, dropout=dropout, batch_first=True
        )
        self.base_branch = nn.Sequential(
            nn.LayerNorm(len(ACTIONS)), nn.Linear(len(ACTIONS), 64), nn.GELU()
        )
        self.meta_branch = nn.Sequential(
            nn.LayerNorm(meta_dim), nn.Linear(meta_dim, 32), nn.GELU()
        )
        fusion_dim = hidden_dim * 3 + 64 + 32
        self.fusion = nn.Sequential(
            nn.LayerNorm(fusion_dim),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.residual_head = nn.Linear(256, len(ACTIONS))
        self.gate_head = nn.Linear(256, len(ACTIONS))
        self.mla_head = nn.Linear(hidden_dim, len(ACTIONS))
        nn.init.zeros_(self.residual_head.weight)
        nn.init.zeros_(self.residual_head.bias)
        nn.init.zeros_(self.gate_head.weight)
        nn.init.constant_(self.gate_head.bias, -2.5)

    def graph_nodes(self) -> torch.Tensor:
        adjacency = self.adjacency
        incoming = adjacency.transpose(0, 1)
        nodes = self.graph_norm_1(
            self.graph_self_1(self.node_embedding)
            + self.graph_out_1(adjacency @ self.node_embedding)
            + self.graph_in_1(incoming @ self.node_embedding)
        )
        nodes = nn.functional.gelu(nodes)
        nodes = self.graph_norm_2(
            self.graph_self_2(nodes)
            + self.graph_out_2(adjacency @ nodes)
            + self.graph_in_2(incoming @ nodes)
        )
        return nn.functional.gelu(nodes)

    def encode_sequence(
        self,
        action_sequence: torch.Tensor,
        statuses: torch.Tensor,
        mask: torch.Tensor,
        mask_last: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch = len(action_sequence)
        nodes = self.graph_nodes()
        table = torch.cat((nodes.new_zeros((1, self.hidden_dim)), nodes), dim=0)
        safe_actions = action_sequence.clone()
        last_positions = mask.long().sum(dim=1).sub(1).clamp_min(0)
        has_history = mask.any(dim=1)
        if mask_last:
            rows = torch.arange(batch, device=action_sequence.device)[has_history]
            safe_actions[rows, last_positions[has_history]] = MASK_ACTION
        normal_ids = safe_actions.clamp(max=len(ACTIONS))
        states = table[normal_ids]
        masked = safe_actions.eq(MASK_ACTION)
        states = torch.where(masked.unsqueeze(-1), self.mask_embedding, states)
        positions = torch.arange(self.max_actions, device=states.device).unsqueeze(0)
        states = states + self.status_embedding(statuses) + self.position_embedding(positions)
        padding = ~mask
        safe_padding = padding.clone()
        safe_padding[~has_history, 0] = False
        encoded = self.sequence_encoder(states, src_key_padding_mask=safe_padding)
        encoded = encoded * mask.unsqueeze(-1).to(encoded.dtype)
        return encoded, last_positions, has_history

    def forward(
        self,
        current: torch.Tensor,
        action_sequence: torch.Tensor,
        statuses: torch.Tensor,
        action_mask: torch.Tensor,
        meta: torch.Tensor,
        base_logits: torch.Tensor,
        compute_mla: bool = False,
    ) -> dict[str, torch.Tensor]:
        query = self.current_projection(current)
        sequence, _, has_history = self.encode_sequence(
            action_sequence, statuses, action_mask, mask_last=False
        )
        padding = ~action_mask
        safe_padding = padding.clone()
        safe_padding[~has_history, 0] = False
        attended, _ = self.cross_attention(
            query.unsqueeze(1), sequence, sequence,
            key_padding_mask=safe_padding, need_weights=False,
        )
        history = attended.squeeze(1)
        history = history * has_history.unsqueeze(-1).to(history.dtype)
        interaction = query * torch.sigmoid(history)
        centered_base = base_logits - base_logits.mean(dim=1, keepdim=True)
        hidden = self.fusion(
            torch.cat(
                (
                    query,
                    history,
                    interaction,
                    self.base_branch(centered_base),
                    self.meta_branch(meta),
                ),
                dim=1,
            )
        )
        residual = self.residual_head(hidden)
        gate = torch.sigmoid(self.gate_head(hidden))
        base_prediction = base_logits.argmax(dim=1)
        active = torch.ones_like(base_prediction, dtype=torch.bool)
        for index in self.protected_indices:
            active &= base_prediction.ne(index)
        logits = base_logits + active.unsqueeze(1).to(residual.dtype) * gate * residual
        output = {"logits": logits, "gate": gate, "active": active}
        if compute_mla:
            masked_sequence, last_positions, has_history = self.encode_sequence(
                action_sequence, statuses, action_mask, mask_last=True
            )
            rows = torch.arange(len(action_sequence), device=action_sequence.device)
            output["mla_logits"] = self.mla_head(masked_sequence[rows, last_positions])
            output["mla_mask"] = has_history
            output["mla_targets"] = action_sequence[rows, last_positions].sub(1).clamp_min(0)
        return output


def export_model(model: GaLTResidual) -> dict[str, torch.Tensor]:
    return {
        name: tensor.detach().cpu().to(torch.float16).contiguous()
        for name, tensor in model.state_dict().items()
    }


def make_model(
    settings: dict[str, Any], adjacency: torch.Tensor
) -> GaLTResidual:
    return GaLTResidual(
        embedding_dim=int(settings["embedding_dim"]),
        meta_dim=int(settings["meta_dim"]),
        hidden_dim=int(settings["hidden_dim"]),
        max_actions=int(settings["max_actions"]),
        dropout=float(settings["dropout"]),
        adjacency=adjacency,
        protected_indices=tuple(int(value) for value in settings["protected_indices"]),
    )


def restore_model(state: dict[str, torch.Tensor], settings: dict[str, Any]) -> GaLTResidual:
    adjacency = state["adjacency"].float()
    model = make_model(settings, adjacency)
    model.load_state_dict({name: tensor.float() for name, tensor in state.items()}, strict=True)
    return model


def normalize_meta(
    raw_meta: torch.Tensor, mean: torch.Tensor, std: torch.Tensor
) -> torch.Tensor:
    return (raw_meta - mean) / std.clamp_min(1e-6)


def galt_loss(
    output: dict[str, torch.Tensor],
    base_logits: torch.Tensor,
    labels: torch.Tensor,
    weights: torch.Tensor,
    args: argparse.Namespace,
) -> tuple[torch.Tensor, dict[str, float]]:
    active = output["active"]
    if active.any():
        action = nn.functional.cross_entropy(
            output["logits"][active], labels[active], weight=weights,
            label_smoothing=args.label_smoothing,
        )
        active_logits = output["logits"][active]
        active_labels = labels[active]
        masked_wrong = base_logits[active].clone()
        masked_wrong.scatter_(1, active_labels.unsqueeze(1), -1e4)
        hard_indices = masked_wrong.argmax(dim=1)
        correct_scores = active_logits.gather(1, active_labels.unsqueeze(1)).squeeze(1)
        hard_scores = active_logits.gather(1, hard_indices.unsqueeze(1)).squeeze(1)
        hard_negative = nn.functional.relu(args.hard_negative_margin - correct_scores + hard_scores).mean()
    else:
        action = output["logits"].sum() * 0.0
        hard_negative = output["logits"].sum() * 0.0
    mla_mask = output["mla_mask"]
    if mla_mask.any():
        mla = nn.functional.cross_entropy(
            output["mla_logits"][mla_mask], output["mla_targets"][mla_mask]
        )
    else:
        mla = output["logits"].sum() * 0.0
    correct_base = base_logits.argmax(dim=1).eq(labels) & active
    if correct_base.any():
        stability = nn.functional.kl_div(
            nn.functional.log_softmax(output["logits"][correct_base], dim=1),
            nn.functional.softmax(base_logits[correct_base], dim=1),
            reduction="batchmean",
        )
    else:
        stability = output["logits"].sum() * 0.0
    total = (
        action
        + args.mla_loss_weight * mla
        + args.hard_negative_weight * hard_negative
        + args.distill_weight * stability
    )
    return total, {
        "action": float(action.detach()),
        "mla": float(mla.detach()),
        "hard": float(hard_negative.detach()),
        "stability": float(stability.detach()),
    }


def train_fold(
    features: dict[str, torch.Tensor],
    labels: torch.Tensor,
    train_rows: np.ndarray,
    adjacency: torch.Tensor,
    settings: dict[str, Any],
    args: argparse.Namespace,
    seed: int,
) -> tuple[GaLTResidual, torch.Tensor, torch.Tensor]:
    device = labels.device
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    train_index_cpu = torch.as_tensor(train_rows, dtype=torch.long)
    raw_train_meta = features["meta"].cpu()[train_index_cpu]
    meta_mean = raw_train_meta.mean(dim=0)
    meta_std = raw_train_meta.std(dim=0)
    meta_std[meta_std < 1e-6] = 1.0
    meta_mean = meta_mean.to(device)
    meta_std = meta_std.to(device)
    model = make_model(settings, adjacency).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    steps_per_epoch = math.ceil(len(train_rows) / args.batch_size)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, steps_per_epoch * args.epochs)
    )
    weights = class_weights(
        labels[torch.as_tensor(train_rows, device=device)].cpu().numpy(), args.class_weight
    )
    if weights is None:
        weights = torch.ones(len(ACTIONS), dtype=torch.float32)
    weights = weights.to(device)
    train_indices = torch.as_tensor(train_rows, dtype=torch.long, device=device)
    for epoch in range(1, args.epochs + 1):
        model.train()
        permutation = train_indices[torch.randperm(len(train_indices), device=device)]
        totals = {"loss": 0.0, "action": 0.0, "mla": 0.0, "hard": 0.0, "stability": 0.0}
        batches = 0
        for start in range(0, len(permutation), args.batch_size):
            selected = permutation[start : start + args.batch_size]
            optimizer.zero_grad(set_to_none=True)
            output = model(
                features["current"][selected].float(),
                features["actions"][selected].long(),
                features["statuses"][selected].long(),
                features["action_mask"][selected],
                normalize_meta(features["meta"][selected].float(), meta_mean, meta_std),
                features["base_logits"][selected].float(),
                compute_mla=True,
            )
            loss, parts = galt_loss(
                output, features["base_logits"][selected].float(), labels[selected], weights, args
            )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            scheduler.step()
            totals["loss"] += float(loss.detach())
            for name, value in parts.items():
                totals[name] += value
            batches += 1
        if epoch == 1 or epoch == args.epochs or epoch % args.log_epochs == 0:
            print(
                f"galt_epoch={epoch}/{args.epochs} "
                + " ".join(f"{name}={value/max(1,batches):.5f}" for name, value in totals.items())
                + f" lr={scheduler.get_last_lr()[0]:.3e}"
            )
    return model.eval(), meta_mean.cpu(), meta_std.cpu()


@torch.no_grad()
def predict_model(
    model: GaLTResidual,
    features: dict[str, torch.Tensor],
    rows: np.ndarray,
    meta_mean: torch.Tensor,
    meta_std: torch.Tensor,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    device = next(model.parameters()).device
    mean = meta_mean.to(device)
    std = meta_std.to(device)
    logits: list[np.ndarray] = []
    gates: list[np.ndarray] = []
    for start in range(0, len(rows), batch_size):
        selected = torch.as_tensor(rows[start : start + batch_size], dtype=torch.long, device=device)
        output = model(
            features["current"][selected].float(),
            features["actions"][selected].long(),
            features["statuses"][selected].long(),
            features["action_mask"][selected],
            normalize_meta(features["meta"][selected].float(), mean, std),
            features["base_logits"][selected].float(),
            compute_mla=False,
        )
        logits.append(output["logits"].float().cpu().numpy())
        gates.append(output["gate"].float().mean(dim=1).cpu().numpy())
    return np.concatenate(logits), np.concatenate(gates)


def settings_from_args(args: argparse.Namespace, embedding_dim: int, meta_dim: int) -> dict[str, Any]:
    protected_indices = [ACTION_TO_LABEL[action] for action in args.protected_actions]
    return {
        "embedding_dim": embedding_dim,
        "meta_dim": meta_dim,
        "hidden_dim": args.hidden_dim,
        "max_actions": args.max_actions,
        "dropout": args.dropout,
        "protected_actions": list(args.protected_actions),
        "protected_indices": protected_indices,
        "folds": args.folds,
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "label_smoothing": args.label_smoothing,
        "class_weight": args.class_weight,
        "mla_loss_weight": args.mla_loss_weight,
        "hard_negative_weight": args.hard_negative_weight,
        "hard_negative_margin": args.hard_negative_margin,
        "distill_weight": args.distill_weight,
        "graph_smoothing": args.graph_smoothing,
        "current_max_length": args.current_max_length,
    }


def validate(args: argparse.Namespace) -> None:
    started = time.monotonic()
    samples, labels, groups = load_training_rows(args.data_dir, args.limit)
    current_metadata = validate_current_cache(samples, args.current_cache_path, args.current_max_length)
    current = load_file(args.current_cache_path, device="cpu")["current"]
    base_logits, fold_ids, splits = reconstruct_attention_oof(
        samples, labels, groups, args.attention_cache_path,
        args.attention_validation_path, args.folds, args.seed,
        args.inference_batch_size,
    )
    print_domain_audit(samples, labels, base_logits)
    actions, statuses, action_mask = history_arrays(samples, args.max_actions)
    meta = raw_meta_features(samples)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    features = {
        "current": current.to(device),
        "actions": actions.to(device),
        "statuses": statuses.to(device),
        "action_mask": action_mask.to(device),
        "meta": meta.to(device),
        "base_logits": torch.from_numpy(base_logits).to(device),
    }
    label_tensor = torch.from_numpy(labels).to(device)
    settings = settings_from_args(args, int(current.shape[1]), int(meta.shape[1]))
    oof_logits = base_logits.copy()
    members: list[dict[str, Any]] = []
    gate_means: list[float] = []
    for fold, (train_rows, valid_rows) in enumerate(splits, start=1):
        adjacency = build_transition_adjacency(
            actions, action_mask, labels, train_rows, args.graph_smoothing
        )
        model, meta_mean, meta_std = train_fold(
            features, label_tensor, train_rows, adjacency, settings, args,
            args.seed + fold * 1000,
        )
        logits, gates = predict_model(
            model, features, valid_rows, meta_mean, meta_std, args.inference_batch_size
        )
        oof_logits[valid_rows] = logits
        gate_means.append(float(gates.mean()))
        members.append(
            {"state": export_model(model), "meta_mean": meta_mean.numpy(), "meta_std": meta_std.numpy()}
        )
        fold_score = fixed_macro_f1(labels[valid_rows], logits.argmax(axis=1))
        print(
            f"galt_oof_fold={fold}/{args.folds} train={len(train_rows):,} valid={len(valid_rows):,} "
            f"macro_f1={fold_score:.6f} mean_gate={gates.mean():.4f}"
        )
        del model
    raw_summary = evaluation_summary(labels, base_logits, oof_logits, fold_ids)
    print(
        f"uncalibrated_galt_delta={raw_summary['delta_macro_f1']:+.6f} "
        f"changes={raw_summary['changes']} fixed={raw_summary['fixed']} broken={raw_summary['broken']} "
        f"fold_deltas={[round(value, 6) for value in raw_summary['fold_deltas']]}"
    )
    bias, _ = tune_bias(
        oof_logits, base_logits, labels, tuple(settings["protected_indices"]), args
    )
    calibrated = apply_active_bias(
        oof_logits, base_logits, bias, tuple(settings["protected_indices"])
    )
    summary = evaluation_summary(labels, base_logits, calibrated, fold_ids)
    approved = bool(
        summary["delta_macro_f1"] >= args.min_oof_gain
        and summary["positive_folds"] >= args.required_positive_folds
        and summary["fixed"] > summary["broken"]
    )
    print_summary(summary)
    print(f"mean_galt_gate={np.mean(gate_means):.4f} class_bias={bias.round(3).tolist()}")
    print(f"quality_gate={'PASS' if approved else 'FAIL'} required_delta={args.min_oof_gain:.6f}")
    artifact = {
        "schema_version": 1,
        "experiment": "27_galt_action_graph_mla",
        "actions": ACTIONS,
        "approved": approved,
        "trained_on_full": False,
        "limited": args.limit is not None,
        "settings": settings,
        "members": members,
        "class_bias": bias,
        "oof_uncalibrated": raw_summary,
        "oof": summary,
        "current_cache": current_metadata,
    }
    args.validation_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, args.validation_out, compress=3)
    metrics = {**artifact, "members": f"{len(members)} fold graph models"}
    args.validation_out.with_suffix(".metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    print(
        f"validation_artifact_saved={args.validation_out} size_mb="
        f"{args.validation_out.stat().st_size/(1024*1024):.1f} elapsed_min={(time.monotonic()-started)/60:.1f}"
    )


def promote(args: argparse.Namespace) -> None:
    artifact = joblib.load(args.validation_out)
    if artifact.get("limited", False):
        raise RuntimeError("A LIMIT validation artifact cannot be promoted")
    if not artifact.get("approved", False) and not args.allow_unapproved:
        raise RuntimeError(
            "Experiment 27 failed its OOF quality gate. Set ALLOW_UNAPPROVED_27=1 only for diagnosis."
        )
    artifact["trained_on_full"] = True
    artifact["training_strategy"] = "five_session_crossfit_fold_local_graph_ensemble"
    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, args.model_out, compress=3)
    print(
        f"model_promoted={args.model_out} members={len(artifact['members'])} approved={artifact['approved']}"
    )


@torch.no_grad()
def ensemble_galt_logits(
    current: torch.Tensor,
    samples: list[dict[str, Any]],
    base_logits: np.ndarray,
    artifact: dict[str, Any],
    batch_size: int,
) -> np.ndarray:
    settings = artifact["settings"]
    actions, statuses, action_mask = history_arrays(samples, int(settings["max_actions"]))
    meta = raw_meta_features(samples)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    features = {
        "current": current.to(device),
        "actions": actions.to(device),
        "statuses": statuses.to(device),
        "action_mask": action_mask.to(device),
        "meta": meta.to(device),
        "base_logits": torch.from_numpy(base_logits).to(device),
    }
    rows = np.arange(len(samples))
    logits: list[np.ndarray] = []
    for member in artifact["members"]:
        model = restore_model(member["state"], settings).to(device).eval()
        member_logits, _ = predict_model(
            model,
            features,
            rows,
            torch.from_numpy(member["meta_mean"]),
            torch.from_numpy(member["meta_std"]),
            batch_size,
        )
        logits.append(member_logits)
        del model
    averaged = np.mean(logits, axis=0, dtype=np.float32)
    return apply_active_bias(
        averaged,
        base_logits,
        np.asarray(artifact["class_bias"], dtype=np.float32),
        tuple(settings["protected_indices"]),
    )


def write_submission(args: argparse.Namespace) -> None:
    artifact = joblib.load(args.model_out)
    if not artifact.get("trained_on_full", False):
        raise ValueError("Prediction requires a promoted experiment-27 artifact")
    attention_artifact = joblib.load(args.attention_model_path)
    samples = load_jsonl(args.data_dir / "test.jsonl")
    attention_features = extract_attention_features(
        samples,
        args.base_model_dir,
        args.head_dir,
        args.extract_batch_size,
        int(attention_artifact["settings"]["max_events"]),
        attention_artifact["settings"].get("correction_weight_override"),
    )
    base_logits = attention_ensemble_logits(
        attention_features, attention_artifact, args.inference_batch_size
    )
    current = extract_current_embeddings(
        samples,
        args.base_model_dir,
        args.current_extract_batch_size,
        int(artifact["settings"]["current_max_length"]),
    )
    logits = ensemble_galt_logits(
        current, samples, base_logits, artifact, args.inference_batch_size
    )
    predictions = logits.argmax(axis=1)
    mapping = {
        str(sample.get("id", "")): ACTIONS[int(prediction)]
        for sample, prediction in zip(samples, predictions, strict=True)
    }
    with (args.data_dir / "sample_submission.csv").open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    args.submission_out.parent.mkdir(parents=True, exist_ok=True)
    with args.submission_out.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["id", "action"])
        writer.writeheader()
        for row in rows:
            writer.writerow({"id": row["id"], "action": mapping[row["id"]]})
    print(f"submission_saved={args.submission_out} rows={len(rows):,}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("cache", "validate", "train-full", "predict"))
    parser.add_argument("--data-dir", type=Path, default=Path("./data"))
    parser.add_argument("--base-model-dir", type=Path, default=Path("./artifacts/mdeberta_08_recency"))
    parser.add_argument("--head-dir", type=Path, default=Path("./artifacts/mdeberta_11_cached_reuse"))
    parser.add_argument("--attention-cache-path", type=Path, default=Path("./artifacts/cache/attention_residual_21.safetensors"))
    parser.add_argument("--attention-validation-path", type=Path, default=Path("./artifacts/attention_residual_21_validation.joblib"))
    parser.add_argument("--attention-model-path", type=Path, default=Path("./artifacts/attention_residual_21_full.joblib"))
    parser.add_argument("--current-cache-path", type=Path, default=Path("./artifacts/cache/galt_current_27.safetensors"))
    parser.add_argument("--validation-out", type=Path, default=Path("./artifacts/galt_action_graph_27_validation.joblib"))
    parser.add_argument("--model-out", type=Path, default=Path("./artifacts/galt_action_graph_27_full.joblib"))
    parser.add_argument("--submission-out", type=Path, default=Path("./output/galt_action_graph_27_submission.csv"))
    parser.add_argument("--current-max-length", type=int, default=256)
    parser.add_argument("--current-extract-batch-size", type=int, default=16)
    parser.add_argument("--extract-batch-size", type=int, default=8)
    parser.add_argument("--inference-batch-size", type=int, default=2048)
    parser.add_argument("--max-actions", type=int, default=8)
    parser.add_argument("--hidden-dim", type=int, default=192)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--required-positive-folds", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=7e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--label-smoothing", type=float, default=0.02)
    parser.add_argument("--class-weight", choices=("none", "balanced", "sqrt_balanced"), default="sqrt_balanced")
    parser.add_argument("--mla-loss-weight", type=float, default=0.20)
    parser.add_argument("--hard-negative-weight", type=float, default=0.12)
    parser.add_argument("--hard-negative-margin", type=float, default=0.40)
    parser.add_argument("--distill-weight", type=float, default=0.05)
    parser.add_argument("--graph-smoothing", type=float, default=0.25)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--protected-actions", default="edit_file,write_file,respond_only")
    parser.add_argument("--calibration-rounds", type=int, default=2)
    parser.add_argument("--calibration-max-abs", type=float, default=0.2)
    parser.add_argument("--calibration-step", type=float, default=0.05)
    parser.add_argument("--min-oof-gain", type=float, default=0.002)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-epochs", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--allow-unapproved", action="store_true")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    args.protected_actions = tuple(
        value.strip() for value in args.protected_actions.split(",") if value.strip()
    )
    unknown = sorted(set(args.protected_actions) - set(ACTIONS))
    if unknown:
        raise ValueError(f"Unknown protected actions: {unknown}")
    if args.hidden_dim % 4:
        raise ValueError("--hidden-dim must be divisible by 4")
    if args.max_actions < 1:
        raise ValueError("--max-actions must be positive")
    if args.folds < 2 or not 1 <= args.required_positive_folds <= args.folds:
        raise ValueError("Invalid fold stability settings")


def main() -> None:
    args = parse_args()
    validate_args(args)
    if args.mode == "cache":
        samples = load_jsonl(args.data_dir / "train.jsonl", limit=args.limit)
        embeddings = extract_current_embeddings(
            samples, args.base_model_dir, args.current_extract_batch_size,
            args.current_max_length,
        )
        write_current_cache(samples, embeddings, args)
    elif args.mode == "validate":
        validate(args)
    elif args.mode == "train-full":
        promote(args)
    else:
        write_submission(args)


if __name__ == "__main__":
    main()
