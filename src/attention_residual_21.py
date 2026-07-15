"""Experiment 21: zero-initialized attention residual over model-11 logits.

The existing model-11 prediction path is frozen and preserved. During one
Transformer pass, this module captures model-08's fusion vector and hidden
states at recent history marker tokens. A small current-to-history attention
adapter predicts only a gated residual over the already calibrated model-11
logits. Five session-group cross-fit adapters form the final ensemble.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
from safetensors.torch import load_file, save_file
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold
from torch import nn
from torch.utils.data import DataLoader

from mdeberta_06_multimodal import (
    ACTIONS,
    ACTION_TO_LABEL,
    ActionDataset,
    batch_to_device,
    class_weights,
    load_artifact,
    load_jsonl,
    load_labels,
    make_collate,
    model_inputs,
    session_id,
    unpack_model_output,
)
from mdeberta_11_cached_reuse import FusionCapture, ids_digest, load_head


EPSILON = 1e-7
INSPECT_LABELS = tuple(range(4))


class EncoderHiddenCapture:
    def __init__(self) -> None:
        self.value: torch.Tensor | None = None

    def __call__(
        self, _module: nn.Module, _inputs: tuple[Any, ...], output: Any
    ) -> None:
        hidden = getattr(output, "last_hidden_state", None)
        if hidden is None and isinstance(output, (tuple, list)) and output:
            hidden = output[0]
        if not isinstance(hidden, torch.Tensor):
            raise RuntimeError("Failed to capture encoder last_hidden_state")
        self.value = hidden


def fixed_macro_f1(labels: np.ndarray, predictions: np.ndarray) -> float:
    return float(
        f1_score(
            labels,
            predictions,
            labels=np.arange(len(ACTIONS)),
            average="macro",
            zero_division=0,
        )
    )


def load_training_rows(
    data_dir: Path, limit: int | None
) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray]:
    samples = load_jsonl(data_dir / "train.jsonl", limit=limit)
    label_map = load_labels(data_dir / "train_labels.csv")
    ids = [str(sample.get("id", "")) for sample in samples]
    if any(not sample_id for sample_id in ids) or len(ids) != len(set(ids)):
        raise ValueError("Training ids must be unique and non-empty")
    labels = np.asarray(
        [ACTION_TO_LABEL[label_map[sample_id]] for sample_id in ids], dtype=np.int64
    )
    groups = np.asarray([session_id(sample_id) for sample_id in ids])
    return samples, labels, groups


def marker_ids(tokenizer: Any) -> tuple[int, int]:
    user_id = int(tokenizer.convert_tokens_to_ids("[HIST_USER]"))
    action_id = int(tokenizer.convert_tokens_to_ids("[HIST_ACTION]"))
    unknown = int(tokenizer.unk_token_id)
    if user_id == unknown or action_id == unknown:
        raise ValueError("Base tokenizer is missing history marker special tokens")
    return user_id, action_id


def gather_marker_states(
    input_ids: torch.Tensor,
    hidden: torch.Tensor,
    user_marker_id: int,
    action_marker_id: int,
    max_events: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch_size, _, hidden_dim = hidden.shape
    states = hidden.new_zeros((batch_size, max_events, hidden_dim))
    roles = torch.zeros((batch_size, max_events), dtype=torch.long, device=hidden.device)
    mask = torch.zeros((batch_size, max_events), dtype=torch.bool, device=hidden.device)
    for row in range(batch_size):
        positions = torch.nonzero(
            input_ids[row].eq(user_marker_id) | input_ids[row].eq(action_marker_id),
            as_tuple=False,
        ).flatten()[:max_events]
        if len(positions) == 0:
            continue
        count = len(positions)
        states[row, :count] = hidden[row, positions]
        roles[row, :count] = torch.where(
            input_ids[row, positions].eq(user_marker_id), 1, 2
        )
        mask[row, :count] = True
    return states, roles, mask


@torch.no_grad()
def extract_features(
    samples: list[dict[str, Any]],
    base_model_dir: Path,
    head_dir: Path,
    batch_size: int,
    max_events: int,
    correction_override: float | None,
) -> dict[str, torch.Tensor]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_model, tokenizer, base_config = load_artifact(base_model_dir, device)
    head, head_config = load_head(head_dir, device)
    loader = DataLoader(
        ActionDataset(samples, None, base_config["feature_config"]),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
        collate_fn=make_collate(tokenizer, int(base_config["max_length"])),
    )
    user_marker_id, action_marker_id = marker_ids(tokenizer)
    fusion_capture = FusionCapture()
    hidden_capture = EncoderHiddenCapture()
    fusion_handle = base_model.classifier.register_forward_pre_hook(fusion_capture)
    hidden_handle = base_model.encoder.register_forward_hook(hidden_capture)
    correction = (
        float(head_config.get("correction_weight", 1.0))
        if correction_override is None
        else correction_override
    )
    bias = torch.tensor(
        head_config.get("class_bias", [0.0] * len(ACTIONS)),
        dtype=torch.float32,
        device=device,
    )
    fusion_rows: list[torch.Tensor] = []
    event_rows: list[torch.Tensor] = []
    role_rows: list[torch.Tensor] = []
    mask_rows: list[torch.Tensor] = []
    logit_rows: list[torch.Tensor] = []
    started = time.monotonic()
    try:
        for step, batch in enumerate(loader, start=1):
            batch = batch_to_device(batch, device)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                raw_output = base_model(**model_inputs(batch))
            raw_logits, _ = unpack_model_output(raw_output)
            if fusion_capture.value is None or hidden_capture.value is None:
                raise RuntimeError("Feature hook did not capture the base model states")
            fusion = fusion_capture.value.float()
            raw_logits = raw_logits.float()
            head_output = head(fusion, raw_logits)
            corrected = raw_logits + correction * (head_output["logits"] - raw_logits)
            corrected = corrected + bias
            events, roles, event_mask = gather_marker_states(
                batch["input_ids"],
                hidden_capture.value,
                user_marker_id,
                action_marker_id,
                max_events,
            )
            fusion_rows.append(fusion.cpu().to(torch.float16))
            event_rows.append(events.cpu().to(torch.float16))
            role_rows.append(roles.cpu().to(torch.int8))
            mask_rows.append(event_mask.cpu())
            logit_rows.append(corrected.cpu().to(torch.float16))
            if step % 500 == 0 or step == len(loader):
                elapsed = time.monotonic() - started
                eta = elapsed / step * (len(loader) - step)
                print(
                    f"feature_step={step}/{len(loader)} rows="
                    f"{min(len(samples), step*batch_size):,}/{len(samples):,} "
                    f"elapsed_min={elapsed/60:.1f} eta_min={eta/60:.1f}"
                )
    finally:
        fusion_handle.remove()
        hidden_handle.remove()
    result = {
        "fusion": torch.cat(fusion_rows).contiguous(),
        "events": torch.cat(event_rows).contiguous(),
        "event_roles": torch.cat(role_rows).contiguous(),
        "event_mask": torch.cat(mask_rows).contiguous(),
        "base_logits": torch.cat(logit_rows).contiguous(),
    }
    print(
        f"features_extracted rows={len(samples):,} fusion_dim={result['fusion'].shape[-1]} "
        f"event_dim={result['events'].shape[-1]} correction_weight={correction:.3f}"
    )
    return result


def write_cache(
    samples: list[dict[str, Any]], features: dict[str, torch.Tensor], args: argparse.Namespace
) -> None:
    args.cache_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(features, args.cache_path)
    metadata = {
        "schema_version": 1,
        "rows": len(samples),
        "ids_sha256": ids_digest(samples),
        "fusion_dim": int(features["fusion"].shape[-1]),
        "event_hidden_dim": int(features["events"].shape[-1]),
        "max_events": args.max_events,
        "base_model_dir": str(args.base_model_dir),
        "head_dir": str(args.head_dir),
        "correction_weight_override": args.correction_weight,
    }
    args.cache_path.with_suffix(".json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"cache_saved={args.cache_path} size_mb="
        f"{args.cache_path.stat().st_size/(1024*1024):.1f}"
    )


def validate_cache(samples: list[dict[str, Any]], cache_path: Path) -> dict[str, Any]:
    metadata_path = cache_path.with_suffix(".json")
    if not cache_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError(f"Missing experiment-21 cache: {cache_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if int(metadata.get("rows", -1)) != len(samples):
        raise ValueError("Experiment-21 cache row count mismatch")
    if metadata.get("ids_sha256") != ids_digest(samples):
        raise ValueError("Experiment-21 cache id order mismatch")
    return metadata


class AttentionResidualAdapter(nn.Module):
    def __init__(
        self,
        fusion_dim: int,
        event_hidden_dim: int,
        attention_dim: int,
        dropout: float,
        max_events: int,
        protected_indices: tuple[int, ...],
    ) -> None:
        super().__init__()
        self.max_events = max_events
        self.protected_indices = protected_indices
        self.query_projection = nn.Sequential(
            nn.LayerNorm(fusion_dim),
            nn.Linear(fusion_dim, attention_dim),
            nn.GELU(),
        )
        self.event_projection = nn.Linear(event_hidden_dim, attention_dim)
        self.role_embedding = nn.Embedding(3, attention_dim, padding_idx=0)
        self.recency_embedding = nn.Embedding(max_events, attention_dim)
        event_layer = nn.TransformerEncoderLayer(
            d_model=attention_dim,
            nhead=4,
            dim_feedforward=attention_dim * 2,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.event_encoder = nn.TransformerEncoder(event_layer, num_layers=1)
        self.cross_attention = nn.MultiheadAttention(
            attention_dim, num_heads=4, dropout=0.1, batch_first=True
        )
        self.base_branch = nn.Sequential(
            nn.LayerNorm(len(ACTIONS)),
            nn.Linear(len(ACTIONS), 64),
            nn.GELU(),
        )
        hidden_dim = attention_dim * 3 + 64
        self.fusion = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.residual_head = nn.Linear(256, len(ACTIONS))
        self.gate_head = nn.Linear(256, len(ACTIONS))
        self.inspect_head = nn.Linear(256, len(INSPECT_LABELS))
        nn.init.zeros_(self.residual_head.weight)
        nn.init.zeros_(self.residual_head.bias)
        nn.init.zeros_(self.gate_head.weight)
        nn.init.constant_(self.gate_head.bias, -2.2)

    def forward(
        self,
        fusion: torch.Tensor,
        events: torch.Tensor,
        event_roles: torch.Tensor,
        event_mask: torch.Tensor,
        base_logits: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        query = self.query_projection(fusion)
        positions = torch.arange(self.max_events, device=fusion.device).unsqueeze(0)
        event_states = (
            self.event_projection(events)
            + self.role_embedding(event_roles)
            + self.recency_embedding(positions)
        )
        padding = ~event_mask
        safe_padding = padding.clone()
        no_events = padding.all(dim=1)
        safe_padding[no_events, 0] = False
        event_states = self.event_encoder(
            event_states, src_key_padding_mask=safe_padding
        )
        valid = event_mask.unsqueeze(-1).to(event_states.dtype)
        history = (event_states * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
        cross, _ = self.cross_attention(
            query.unsqueeze(1),
            event_states,
            event_states,
            key_padding_mask=safe_padding,
            need_weights=False,
        )
        cross = cross.squeeze(1)
        history = history * (~no_events).unsqueeze(-1).to(history.dtype)
        cross = cross * (~no_events).unsqueeze(-1).to(cross.dtype)
        centered_base = base_logits - base_logits.mean(dim=-1, keepdim=True)
        hidden = self.fusion(
            torch.cat(
                (query, history, cross, self.base_branch(centered_base)), dim=-1
            )
        )
        residual = self.residual_head(hidden)
        gate = torch.sigmoid(self.gate_head(hidden))
        base_prediction = base_logits.argmax(dim=-1)
        active = torch.ones_like(base_prediction, dtype=torch.bool)
        for index in self.protected_indices:
            active &= base_prediction.ne(index)
        final_logits = base_logits + active.unsqueeze(-1).to(residual.dtype) * gate * residual
        return {
            "logits": final_logits,
            "inspect_logits": self.inspect_head(hidden),
            "gate": gate,
            "active": active,
        }


def export_model(model: AttentionResidualAdapter) -> dict[str, torch.Tensor]:
    return {
        name: tensor.detach().cpu().to(torch.float16).contiguous()
        for name, tensor in model.state_dict().items()
    }


def restore_model(
    state: dict[str, torch.Tensor], settings: dict[str, Any]
) -> AttentionResidualAdapter:
    model = AttentionResidualAdapter(
        int(settings["fusion_dim"]),
        int(settings["event_hidden_dim"]),
        int(settings["attention_dim"]),
        float(settings["dropout"]),
        int(settings["max_events"]),
        tuple(int(value) for value in settings["protected_indices"]),
    )
    model.load_state_dict(
        {name: tensor.float() for name, tensor in state.items()}, strict=True
    )
    return model


def adapter_loss(
    output: dict[str, torch.Tensor],
    base_logits: torch.Tensor,
    labels: torch.Tensor,
    weights: torch.Tensor,
    args: argparse.Namespace,
) -> tuple[torch.Tensor, dict[str, float]]:
    active = output["active"]
    if active.any():
        action = nn.functional.cross_entropy(
            output["logits"][active],
            labels[active],
            weight=weights,
            label_smoothing=args.label_smoothing,
        )
    else:
        action = output["logits"].sum() * 0.0
    inspect = labels.lt(len(INSPECT_LABELS)) & active
    if inspect.any():
        inspect_loss = nn.functional.cross_entropy(
            output["inspect_logits"][inspect], labels[inspect]
        )
    else:
        inspect_loss = output["inspect_logits"].sum() * 0.0
    correct_base = base_logits.argmax(dim=-1).eq(labels) & active
    if correct_base.any():
        stability = nn.functional.kl_div(
            nn.functional.log_softmax(output["logits"][correct_base], dim=-1),
            nn.functional.softmax(base_logits[correct_base], dim=-1),
            reduction="batchmean",
        )
    else:
        stability = output["logits"].sum() * 0.0
    total = (
        action
        + args.inspect_loss_weight * inspect_loss
        + args.distill_weight * stability
    )
    return total, {
        "action": float(action.detach()),
        "inspect": float(inspect_loss.detach()),
        "stability": float(stability.detach()),
    }


def make_adapter(settings: dict[str, Any]) -> AttentionResidualAdapter:
    return AttentionResidualAdapter(
        int(settings["fusion_dim"]),
        int(settings["event_hidden_dim"]),
        int(settings["attention_dim"]),
        float(settings["dropout"]),
        int(settings["max_events"]),
        tuple(int(value) for value in settings["protected_indices"]),
    )


def train_fold_model(
    features: dict[str, torch.Tensor],
    labels: torch.Tensor,
    train_rows: np.ndarray,
    settings: dict[str, Any],
    args: argparse.Namespace,
    seed: int,
) -> AttentionResidualAdapter:
    device = labels.device
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = make_adapter(settings).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    steps_per_epoch = math.ceil(len(train_rows) / args.batch_size)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, steps_per_epoch * args.epochs)
    )
    weights = class_weights(labels[torch.as_tensor(train_rows, device=device)].cpu().numpy(), args.class_weight)
    if weights is None:
        weights = torch.ones(len(ACTIONS), dtype=torch.float32)
    weights = weights.to(device)
    train_indices = torch.as_tensor(train_rows, dtype=torch.long, device=device)
    for epoch in range(1, args.epochs + 1):
        model.train()
        permutation = train_indices[torch.randperm(len(train_indices), device=device)]
        totals = {"loss": 0.0, "action": 0.0, "inspect": 0.0, "stability": 0.0}
        batches = 0
        for start in range(0, len(permutation), args.batch_size):
            selected = permutation[start : start + args.batch_size]
            optimizer.zero_grad(set_to_none=True)
            output = model(
                features["fusion"][selected].float(),
                features["events"][selected].float(),
                features["event_roles"][selected].long(),
                features["event_mask"][selected],
                features["base_logits"][selected].float(),
            )
            loss, parts = adapter_loss(
                output,
                features["base_logits"][selected].float(),
                labels[selected],
                weights,
                args,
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
                f"adapter_epoch={epoch}/{args.epochs} "
                + " ".join(
                    f"{name}={value/max(1,batches):.5f}" for name, value in totals.items()
                )
                + f" lr={scheduler.get_last_lr()[0]:.3e}"
            )
    return model.eval()


@torch.no_grad()
def predict_adapter(
    model: AttentionResidualAdapter,
    features: dict[str, torch.Tensor],
    rows: np.ndarray,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    device = next(model.parameters()).device
    logits: list[np.ndarray] = []
    gates: list[np.ndarray] = []
    for start in range(0, len(rows), batch_size):
        selected = torch.as_tensor(
            rows[start : start + batch_size], dtype=torch.long, device=device
        )
        output = model(
            features["fusion"][selected].float(),
            features["events"][selected].float(),
            features["event_roles"][selected].long(),
            features["event_mask"][selected],
            features["base_logits"][selected].float(),
        )
        logits.append(output["logits"].float().cpu().numpy())
        gates.append(output["gate"].float().mean(dim=-1).cpu().numpy())
    return np.concatenate(logits), np.concatenate(gates)


def fold_splits(
    labels: np.ndarray, groups: np.ndarray, folds: int, seed: int
) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
    splitter = GroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    assignments = np.full(len(labels), -1, dtype=np.int16)
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for fold, (train_rows, valid_rows) in enumerate(
        splitter.split(labels, labels, groups=groups)
    ):
        assignments[valid_rows] = fold
        splits.append((train_rows, valid_rows))
    if (assignments < 0).any():
        raise RuntimeError("Incomplete session OOF split")
    return assignments, splits


def apply_active_bias(
    logits: np.ndarray,
    base_logits: np.ndarray,
    bias: np.ndarray,
    protected_indices: tuple[int, ...],
) -> np.ndarray:
    base_predictions = base_logits.argmax(axis=1)
    active = ~np.isin(base_predictions, np.asarray(protected_indices))
    return logits + active[:, None].astype(np.float32) * bias[None, :]


def tune_bias(
    logits: np.ndarray,
    base_logits: np.ndarray,
    labels: np.ndarray,
    protected_indices: tuple[int, ...],
    args: argparse.Namespace,
) -> tuple[np.ndarray, float]:
    bias = np.zeros(len(ACTIONS), dtype=np.float32)
    predictions = apply_active_bias(logits, base_logits, bias, protected_indices).argmax(axis=1)
    best = fixed_macro_f1(labels, predictions)
    values = np.arange(
        -args.calibration_max_abs,
        args.calibration_max_abs + args.calibration_step * 0.5,
        args.calibration_step,
        dtype=np.float32,
    )
    for _ in range(args.calibration_rounds):
        changed = False
        for action in range(len(ACTIONS)):
            original = float(bias[action])
            best_value = original
            best_action_score = best
            for value in values:
                bias[action] = value
                candidate = apply_active_bias(
                    logits, base_logits, bias, protected_indices
                ).argmax(axis=1)
                score = fixed_macro_f1(labels, candidate)
                if score > best_action_score:
                    best_action_score = score
                    best_value = float(value)
            bias[action] = best_value
            if best_value != original:
                changed = True
                best = best_action_score
        if not changed:
            break
    bias -= bias.mean()
    predictions = apply_active_bias(
        logits, base_logits, bias, protected_indices
    ).argmax(axis=1)
    return bias, fixed_macro_f1(labels, predictions)


def evaluation_summary(
    labels: np.ndarray,
    base_logits: np.ndarray,
    final_logits: np.ndarray,
    fold_ids: np.ndarray,
) -> dict[str, Any]:
    base_predictions = base_logits.argmax(axis=1)
    predictions = final_logits.argmax(axis=1)
    base_macro = fixed_macro_f1(labels, base_predictions)
    final_macro = fixed_macro_f1(labels, predictions)
    fold_deltas = []
    for fold in sorted(set(int(value) for value in fold_ids)):
        rows = fold_ids == fold
        fold_deltas.append(
            fixed_macro_f1(labels[rows], predictions[rows])
            - fixed_macro_f1(labels[rows], base_predictions[rows])
        )
    base_per = f1_score(
        labels,
        base_predictions,
        labels=np.arange(len(ACTIONS)),
        average=None,
        zero_division=0,
    )
    final_per = f1_score(
        labels,
        predictions,
        labels=np.arange(len(ACTIONS)),
        average=None,
        zero_division=0,
    )
    return {
        "rows": len(labels),
        "base_macro_f1": base_macro,
        "final_macro_f1": final_macro,
        "delta_macro_f1": final_macro - base_macro,
        "base_accuracy": float(accuracy_score(labels, base_predictions)),
        "final_accuracy": float(accuracy_score(labels, predictions)),
        "fixed": int(((base_predictions != labels) & (predictions == labels)).sum()),
        "broken": int(((base_predictions == labels) & (predictions != labels)).sum()),
        "changes": int((base_predictions != predictions).sum()),
        "fold_deltas": fold_deltas,
        "positive_folds": sum(delta > 0 for delta in fold_deltas),
        "per_class": {
            action: {
                "base_f1": float(base),
                "final_f1": float(final),
                "delta": float(final - base),
            }
            for action, base, final in zip(ACTIONS, base_per, final_per, strict=True)
        },
    }


def print_summary(summary: dict[str, Any]) -> None:
    print(
        f"session_oof rows={summary['rows']:,} "
        f"base_macro_f1={summary['base_macro_f1']:.6f} "
        f"final_macro_f1={summary['final_macro_f1']:.6f} "
        f"delta={summary['delta_macro_f1']:+.6f} "
        f"changes={summary['changes']} fixed={summary['fixed']} broken={summary['broken']}"
    )
    print(
        f"fold_deltas={[round(value, 6) for value in summary['fold_deltas']]} "
        f"positive_folds={summary['positive_folds']}/{len(summary['fold_deltas'])}"
    )
    print("validation_per_class_f1:")
    for action in ACTIONS:
        row = summary["per_class"][action]
        print(
            f"  {action:18s} base={row['base_f1']:.6f} "
            f"final={row['final_f1']:.6f} delta={row['delta']:+.6f}"
        )


def settings_from_args(
    args: argparse.Namespace, metadata: dict[str, Any]
) -> dict[str, Any]:
    protected_indices = tuple(ACTION_TO_LABEL[action] for action in args.protected_actions)
    return {
        "fusion_dim": int(metadata["fusion_dim"]),
        "event_hidden_dim": int(metadata["event_hidden_dim"]),
        "attention_dim": args.attention_dim,
        "dropout": args.dropout,
        "max_events": args.max_events,
        "protected_actions": list(args.protected_actions),
        "protected_indices": list(protected_indices),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "label_smoothing": args.label_smoothing,
        "class_weight": args.class_weight,
        "inspect_loss_weight": args.inspect_loss_weight,
        "distill_weight": args.distill_weight,
        "seed": args.seed,
        "correction_weight_override": args.correction_weight,
    }


def validate(args: argparse.Namespace) -> None:
    started = time.monotonic()
    samples, labels, groups = load_training_rows(args.data_dir, args.limit)
    metadata = validate_cache(samples, args.cache_path)
    if int(metadata.get("max_events", -1)) != args.max_events:
        raise ValueError("Cache max_events does not match --max-events")
    if metadata.get("correction_weight_override") != args.correction_weight:
        raise ValueError("Cache correction weight does not match validation settings")
    cached = load_file(args.cache_path, device="cpu")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    features = {
        "fusion": cached["fusion"].to(device),
        "events": cached["events"].to(device),
        "event_roles": cached["event_roles"].to(device),
        "event_mask": cached["event_mask"].to(device),
        "base_logits": cached["base_logits"].to(device),
    }
    label_tensor = torch.from_numpy(labels).to(device)
    settings = settings_from_args(args, metadata)
    fold_ids, splits = fold_splits(labels, groups, args.folds, args.seed)
    oof_logits = cached["base_logits"].float().numpy()
    fold_states: list[dict[str, torch.Tensor]] = []
    gate_means: list[float] = []
    for fold, (train_rows, valid_rows) in enumerate(splits, start=1):
        model = train_fold_model(
            features,
            label_tensor,
            train_rows,
            settings,
            args,
            args.seed + fold * 1000,
        )
        logits, gates = predict_adapter(
            model, features, valid_rows, args.inference_batch_size
        )
        oof_logits[valid_rows] = logits
        gate_means.append(float(gates.mean()))
        fold_states.append(export_model(model))
        print(
            f"oof_fold={fold}/{args.folds} train={len(train_rows):,} "
            f"valid={len(valid_rows):,} mean_gate={gates.mean():.4f}"
        )
        del model
    base_logits = cached["base_logits"].float().numpy()
    raw_summary = evaluation_summary(labels, base_logits, oof_logits, fold_ids)
    print(
        f"uncalibrated_attention_delta={raw_summary['delta_macro_f1']:+.6f} "
        f"changes={raw_summary['changes']} fixed={raw_summary['fixed']} "
        f"broken={raw_summary['broken']} fold_deltas="
        f"{[round(value, 6) for value in raw_summary['fold_deltas']]}"
    )
    bias, _ = tune_bias(
        oof_logits,
        base_logits,
        labels,
        tuple(settings["protected_indices"]),
        args,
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
    print(
        f"mean_attention_gate={np.mean(gate_means):.4f} "
        f"class_bias={bias.round(3).tolist()}"
    )
    print(
        f"quality_gate={'PASS' if approved else 'FAIL'} "
        f"required_delta={args.min_oof_gain:.6f}"
    )
    artifact = {
        "schema_version": 1,
        "experiment": "21_zero_init_attention_residual",
        "actions": ACTIONS,
        "approved": approved,
        "trained_on_full": False,
        "proxy_base": True,
        "limited": args.limit is not None,
        "settings": settings,
        "model_states": fold_states,
        "class_bias": bias,
        "oof_uncalibrated": raw_summary,
        "oof": summary,
    }
    args.validation_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, args.validation_out, compress=3)
    metrics = {**artifact, "model_states": f"{len(fold_states)} fold models"}
    args.validation_out.with_suffix(".metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    print(
        f"validation_artifact_saved={args.validation_out} size_mb="
        f"{args.validation_out.stat().st_size/(1024*1024):.1f} "
        f"elapsed_min={(time.monotonic()-started)/60:.1f}"
    )


def promote(args: argparse.Namespace) -> None:
    artifact = joblib.load(args.validation_out)
    if artifact.get("limited", False):
        raise RuntimeError("A LIMIT validation artifact cannot be promoted for submission")
    if not artifact.get("approved", False) and not args.allow_unapproved:
        raise RuntimeError(
            "Experiment 21 did not pass its OOF gate. "
            "Use ALLOW_UNAPPROVED_21=1 only for a diagnostic submission."
        )
    if tuple(artifact.get("actions", ())) != ACTIONS:
        raise ValueError("Action order mismatch")
    artifact["trained_on_full"] = True
    artifact["training_strategy"] = "five_session_crossfit_attention_ensemble"
    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, args.model_out, compress=3)
    print(
        f"model_promoted={args.model_out} members={len(artifact['model_states'])} "
        f"approved={artifact['approved']}"
    )


@torch.no_grad()
def ensemble_logits(
    features: dict[str, torch.Tensor],
    artifact: dict[str, Any],
    batch_size: int,
) -> np.ndarray:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_features = {name: tensor.to(device) for name, tensor in features.items()}
    rows = np.arange(len(features["fusion"]))
    member_logits = []
    for state in artifact["model_states"]:
        model = restore_model(state, artifact["settings"]).to(device).eval()
        logits, _ = predict_adapter(model, device_features, rows, batch_size)
        member_logits.append(logits)
        del model
    averaged = np.mean(member_logits, axis=0, dtype=np.float32)
    base_logits = features["base_logits"].float().numpy()
    return apply_active_bias(
        averaged,
        base_logits,
        np.asarray(artifact["class_bias"], dtype=np.float32),
        tuple(artifact["settings"]["protected_indices"]),
    )


def write_submission(args: argparse.Namespace) -> None:
    artifact = joblib.load(args.model_out)
    if not artifact.get("trained_on_full", False):
        raise ValueError("Prediction requires a promoted experiment-21 artifact")
    samples = load_jsonl(args.data_dir / "test.jsonl")
    features = extract_features(
        samples,
        args.base_model_dir,
        args.head_dir,
        args.extract_batch_size,
        int(artifact["settings"]["max_events"]),
        artifact["settings"].get("correction_weight_override"),
    )
    logits = ensemble_logits(features, artifact, args.inference_batch_size)
    predictions = logits.argmax(axis=1)
    mapping = {
        str(sample.get("id", "")): ACTIONS[int(prediction)]
        for sample, prediction in zip(samples, predictions, strict=True)
    }
    with (args.data_dir / "sample_submission.csv").open(
        newline="", encoding="utf-8-sig"
    ) as file:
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
    parser.add_argument("--cache-path", type=Path, default=Path("./artifacts/cache/attention_residual_21.safetensors"))
    parser.add_argument("--validation-out", type=Path, default=Path("./artifacts/attention_residual_21_validation.joblib"))
    parser.add_argument("--model-out", type=Path, default=Path("./artifacts/attention_residual_21_full.joblib"))
    parser.add_argument("--submission-out", type=Path, default=Path("./output/attention_residual_21_submission.csv"))
    parser.add_argument("--max-events", type=int, default=6)
    parser.add_argument("--extract-batch-size", type=int, default=8)
    parser.add_argument("--attention-dim", type=int, default=192)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--required-positive-folds", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--inference-batch-size", type=int, default=2048)
    parser.add_argument("--learning-rate", type=float, default=8e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--label-smoothing", type=float, default=0.02)
    parser.add_argument("--class-weight", choices=("none", "balanced", "sqrt_balanced"), default="sqrt_balanced")
    parser.add_argument("--inspect-loss-weight", type=float, default=0.4)
    parser.add_argument("--distill-weight", type=float, default=0.05)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--protected-actions", default="edit_file,write_file,respond_only")
    parser.add_argument("--calibration-rounds", type=int, default=2)
    parser.add_argument("--calibration-max-abs", type=float, default=0.2)
    parser.add_argument("--calibration-step", type=float, default=0.05)
    parser.add_argument("--min-oof-gain", type=float, default=0.003)
    parser.add_argument("--correction-weight", type=float, default=None)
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
    if args.attention_dim % 4:
        raise ValueError("--attention-dim must be divisible by 4")
    if args.folds < 2 or not 1 <= args.required_positive_folds <= args.folds:
        raise ValueError("Invalid fold stability settings")


def main() -> None:
    args = parse_args()
    validate_args(args)
    if args.mode == "cache":
        samples = load_jsonl(args.data_dir / "train.jsonl", limit=args.limit)
        features = extract_features(
            samples,
            args.base_model_dir,
            args.head_dir,
            args.extract_batch_size,
            args.max_events,
            args.correction_weight,
        )
        write_cache(samples, features, args)
    elif args.mode == "validate":
        validate(args)
    elif args.mode == "train-full":
        promote(args)
    else:
        write_submission(args)


if __name__ == "__main__":
    main()
