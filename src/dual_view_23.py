"""Experiment 23: normalized-current-prompt dual-view residual over model 21.

The raw view and experiment-21 prediction path stay frozen.  A second, short
pass through the same offline mDeBERTa encoder sees only a canonicalized
current prompt.  A small cross-view adapter predicts a zero-initialized gated
residual over session-OOF experiment-21 logits.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import re
import time
import unicodedata
from pathlib import Path, PurePosixPath
from typing import Any

import joblib
import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.utils.data import DataLoader, Dataset

import attention_residual_21 as r21
from mdeberta_06_multimodal import (
    ACTIONS,
    ACTION_TO_LABEL,
    ActionDataset,
    batch_to_device,
    class_weights,
    load_artifact,
    load_jsonl,
    make_collate,
    model_inputs,
    unpack_model_output,
)
from mdeberta_11_cached_reuse import FusionCapture, ids_digest


INSPECT_LABELS = tuple(range(4))
NORMALIZATION_VERSION = "23_nfkc_casefold_code_url_email_uuid_hash_path_number_v1"

CODE_BLOCK_RE = re.compile(r"```[\s\S]*?```", re.MULTILINE)
URL_RE = re.compile(r"\b(?:https?://|www\.)\S+", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b")
UUID_RE = re.compile(
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}\b",
    re.IGNORECASE,
)
HASH_RE = re.compile(r"\b(?:0x)?[0-9a-f]{10,}\b", re.IGNORECASE)
PATH_RE = re.compile(
    r"(?:(?:[A-Za-z]:[\\/]|\.\.?[\\/]|/)[^\s'\"<>]+|(?:[\w.@+-]+[\\/]){1,}[\w.@+-]+)"
)
NUMBER_RE = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w.])")
SPACE_RE = re.compile(r"\s+")


def normalize_path(match: re.Match[str]) -> str:
    raw = match.group(0).replace("\\", "/").rstrip(".,;:!?)]}")
    suffix = PurePosixPath(raw).suffix.lower()
    if suffix and 1 < len(suffix) <= 10 and suffix[1:].isalnum():
        return f" <PATH{suffix}> "
    return " <PATH> "


def normalize_current_prompt(value: Any) -> str:
    """Canonicalize volatile spans while the separate raw view preserves them."""

    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    text = CODE_BLOCK_RE.sub(" <CODE_BLOCK> ", text)
    text = URL_RE.sub(" <URL> ", text)
    text = EMAIL_RE.sub(" <EMAIL> ", text)
    text = UUID_RE.sub(" <UUID> ", text)
    text = HASH_RE.sub(" <HASH> ", text)
    text = PATH_RE.sub(normalize_path, text)
    text = NUMBER_RE.sub(" <NUM> ", text)
    return SPACE_RE.sub(" ", text).strip() or "<EMPTY>"


class NormalizedPromptDataset(Dataset):
    """Reuse model-08 structured features but replace text with normalized prompt only."""

    def __init__(
        self, samples: list[dict[str, Any]], feature_config: dict[str, Any]
    ) -> None:
        self.samples = samples
        self.base = ActionDataset(samples, None, feature_config)

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = self.base[index]
        prompt = normalize_current_prompt(self.samples[index].get("current_prompt", ""))
        item["text"] = f"[CURRENT]\nNORMALIZED_CURRENT_PROMPT\n{prompt}"
        return item


@torch.no_grad()
def extract_normalized_features(
    samples: list[dict[str, Any]],
    base_model_dir: Path,
    batch_size: int,
    max_length: int,
) -> dict[str, torch.Tensor]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_model, tokenizer, base_config = load_artifact(base_model_dir, device)
    loader = DataLoader(
        NormalizedPromptDataset(samples, base_config["feature_config"]),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
        collate_fn=make_collate(tokenizer, max_length),
    )
    capture = FusionCapture()
    handle = base_model.classifier.register_forward_pre_hook(capture)
    fusion_rows: list[torch.Tensor] = []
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
                output = base_model(**model_inputs(batch))
            logits, _ = unpack_model_output(output)
            if capture.value is None:
                raise RuntimeError("Failed to capture normalized fusion vector")
            fusion_rows.append(capture.value.detach().cpu().to(torch.float16))
            logit_rows.append(logits.detach().cpu().to(torch.float16))
            if step % 500 == 0 or step == len(loader):
                elapsed = time.monotonic() - started
                eta = elapsed / step * (len(loader) - step)
                print(
                    f"normalized_step={step}/{len(loader)} rows="
                    f"{min(len(samples), step*batch_size):,}/{len(samples):,} "
                    f"elapsed_min={elapsed/60:.1f} eta_min={eta/60:.1f}"
                )
    finally:
        handle.remove()
    features = {
        "norm_fusion": torch.cat(fusion_rows).contiguous(),
        "norm_logits": torch.cat(logit_rows).contiguous(),
    }
    print(
        f"normalized_features rows={len(samples):,} "
        f"fusion_dim={features['norm_fusion'].shape[-1]} max_length={max_length}"
    )
    return features


def write_normalized_cache(
    samples: list[dict[str, Any]],
    features: dict[str, torch.Tensor],
    args: argparse.Namespace,
) -> None:
    args.norm_cache.parent.mkdir(parents=True, exist_ok=True)
    save_file(features, args.norm_cache)
    metadata = {
        "schema_version": 1,
        "experiment": "23_normalized_current_prompt_view",
        "rows": len(samples),
        "ids_sha256": ids_digest(samples),
        "fusion_dim": int(features["norm_fusion"].shape[-1]),
        "max_length": args.normalized_max_length,
        "normalization_version": NORMALIZATION_VERSION,
        "base_model_dir": str(args.base_model_dir),
    }
    args.norm_cache.with_suffix(".json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"normalized_cache_saved={args.norm_cache} rows={len(samples):,} "
        f"size_mb={args.norm_cache.stat().st_size/(1024*1024):.1f}"
    )


def validate_normalized_cache(
    samples: list[dict[str, Any]], args: argparse.Namespace
) -> dict[str, Any]:
    metadata_path = args.norm_cache.with_suffix(".json")
    if not args.norm_cache.is_file() or not metadata_path.is_file():
        raise FileNotFoundError(f"Missing experiment-23 cache: {args.norm_cache}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if int(metadata.get("rows", -1)) != len(samples):
        raise ValueError("Experiment-23 normalized cache row count mismatch")
    if metadata.get("ids_sha256") != ids_digest(samples):
        raise ValueError("Experiment-23 normalized cache id order mismatch")
    if int(metadata.get("max_length", -1)) != args.normalized_max_length:
        raise ValueError("Experiment-23 normalized cache max_length mismatch")
    if metadata.get("normalization_version") != NORMALIZATION_VERSION:
        raise ValueError("Experiment-23 normalization version mismatch")
    return metadata


class DualViewResidualAdapter(nn.Module):
    def __init__(
        self,
        fusion_dim: int,
        view_dim: int,
        dropout: float,
        protected_indices: tuple[int, ...],
    ) -> None:
        super().__init__()
        self.protected_indices = protected_indices
        self.raw_projection = nn.Sequential(
            nn.LayerNorm(fusion_dim),
            nn.Linear(fusion_dim, view_dim),
            nn.GELU(),
        )
        self.norm_projection = nn.Sequential(
            nn.LayerNorm(fusion_dim),
            nn.Linear(fusion_dim, view_dim),
            nn.GELU(),
        )
        self.cross_attention = nn.MultiheadAttention(
            view_dim, num_heads=4, dropout=0.1, batch_first=True
        )
        self.view_gate = nn.Sequential(
            nn.LayerNorm(view_dim * 3),
            nn.Linear(view_dim * 3, view_dim),
            nn.Sigmoid(),
        )
        self.base_branch = nn.Sequential(
            nn.LayerNorm(len(ACTIONS)),
            nn.Linear(len(ACTIONS), 64),
            nn.GELU(),
        )
        self.norm_logit_branch = nn.Sequential(
            nn.LayerNorm(len(ACTIONS)),
            nn.Linear(len(ACTIONS), 64),
            nn.GELU(),
        )
        combined_dim = view_dim * 6 + 128
        self.fusion = nn.Sequential(
            nn.LayerNorm(combined_dim),
            nn.Dropout(dropout),
            nn.Linear(combined_dim, 320),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(320, 256),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.residual_head = nn.Linear(256, len(ACTIONS))
        self.residual_gate = nn.Linear(256, len(ACTIONS))
        self.inspect_head = nn.Linear(256, len(INSPECT_LABELS))
        self.normalized_aux_head = nn.Linear(view_dim, len(ACTIONS))
        nn.init.zeros_(self.residual_head.weight)
        nn.init.zeros_(self.residual_head.bias)
        nn.init.zeros_(self.residual_gate.weight)
        nn.init.constant_(self.residual_gate.bias, -2.2)

    def forward(
        self,
        raw_fusion: torch.Tensor,
        norm_fusion: torch.Tensor,
        norm_logits: torch.Tensor,
        base_logits: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        raw = self.raw_projection(raw_fusion)
        normalized = self.norm_projection(norm_fusion)
        view_tokens = torch.stack((raw, normalized), dim=1)
        attended, _ = self.cross_attention(
            raw.unsqueeze(1), view_tokens, view_tokens, need_weights=False
        )
        attended = attended.squeeze(1)
        difference = normalized - raw
        absolute_difference = difference.abs()
        gate = self.view_gate(torch.cat((raw, normalized, absolute_difference), dim=-1))
        blended = raw + gate * difference
        centered_base = base_logits - base_logits.mean(dim=-1, keepdim=True)
        centered_norm = norm_logits - norm_logits.mean(dim=-1, keepdim=True)
        hidden = self.fusion(
            torch.cat(
                (
                    raw,
                    normalized,
                    absolute_difference,
                    raw * normalized,
                    attended,
                    blended,
                    self.base_branch(centered_base),
                    self.norm_logit_branch(centered_norm),
                ),
                dim=-1,
            )
        )
        residual = self.residual_head(hidden)
        residual_gate = torch.sigmoid(self.residual_gate(hidden))
        base_prediction = base_logits.argmax(dim=-1)
        active = torch.ones_like(base_prediction, dtype=torch.bool)
        for index in self.protected_indices:
            active &= base_prediction.ne(index)
        final = base_logits + active.unsqueeze(-1).to(residual.dtype) * residual_gate * residual
        return {
            "logits": final,
            "inspect_logits": self.inspect_head(hidden),
            "normalized_aux_logits": self.normalized_aux_head(normalized),
            "residual_gate": residual_gate,
            "view_gate": gate,
            "active": active,
        }


def make_adapter(settings: dict[str, Any]) -> DualViewResidualAdapter:
    return DualViewResidualAdapter(
        int(settings["fusion_dim"]),
        int(settings["view_dim"]),
        float(settings["dropout"]),
        tuple(int(value) for value in settings["protected_indices"]),
    )


def export_model(model: DualViewResidualAdapter) -> dict[str, torch.Tensor]:
    return {
        name: tensor.detach().cpu().to(torch.float16).contiguous()
        for name, tensor in model.state_dict().items()
    }


def restore_model(
    state: dict[str, torch.Tensor], settings: dict[str, Any]
) -> DualViewResidualAdapter:
    model = make_adapter(settings)
    model.load_state_dict(
        {name: tensor.float() for name, tensor in state.items()}, strict=True
    )
    return model


def dual_view_loss(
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
    normalized_aux = nn.functional.cross_entropy(
        output["normalized_aux_logits"],
        labels,
        weight=weights,
        label_smoothing=args.label_smoothing,
    )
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
        + args.normalized_aux_weight * normalized_aux
        + args.inspect_loss_weight * inspect_loss
        + args.distill_weight * stability
    )
    return total, {
        "action": float(action.detach()),
        "norm_aux": float(normalized_aux.detach()),
        "inspect": float(inspect_loss.detach()),
        "stability": float(stability.detach()),
    }


def train_fold_model(
    features: dict[str, torch.Tensor],
    labels: torch.Tensor,
    train_rows: np.ndarray,
    settings: dict[str, Any],
    args: argparse.Namespace,
    seed: int,
) -> DualViewResidualAdapter:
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
    weights = class_weights(
        labels[torch.as_tensor(train_rows, device=device)].cpu().numpy(),
        args.class_weight,
    )
    if weights is None:
        weights = torch.ones(len(ACTIONS), dtype=torch.float32)
    weights = weights.to(device)
    indices = torch.as_tensor(train_rows, dtype=torch.long, device=device)
    for epoch in range(1, args.epochs + 1):
        model.train()
        permutation = indices[torch.randperm(len(indices), device=device)]
        totals = {
            "loss": 0.0,
            "action": 0.0,
            "norm_aux": 0.0,
            "inspect": 0.0,
            "stability": 0.0,
        }
        batches = 0
        for start in range(0, len(permutation), args.batch_size):
            selected = permutation[start : start + args.batch_size]
            optimizer.zero_grad(set_to_none=True)
            output = model(
                features["raw_fusion"][selected].float(),
                features["norm_fusion"][selected].float(),
                features["norm_logits"][selected].float(),
                features["base_logits"][selected].float(),
            )
            loss, parts = dual_view_loss(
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
                f"dual_epoch={epoch}/{args.epochs} "
                + " ".join(
                    f"{name}={value/max(1,batches):.5f}" for name, value in totals.items()
                )
                + f" lr={scheduler.get_last_lr()[0]:.3e}"
            )
    return model.eval()


@torch.no_grad()
def predict_adapter(
    model: DualViewResidualAdapter,
    features: dict[str, torch.Tensor],
    rows: np.ndarray,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    device = next(model.parameters()).device
    logits: list[np.ndarray] = []
    residual_gates: list[np.ndarray] = []
    view_gates: list[np.ndarray] = []
    for start in range(0, len(rows), batch_size):
        selected = torch.as_tensor(
            rows[start : start + batch_size], dtype=torch.long, device=device
        )
        output = model(
            features["raw_fusion"][selected].float(),
            features["norm_fusion"][selected].float(),
            features["norm_logits"][selected].float(),
            features["base_logits"][selected].float(),
        )
        logits.append(output["logits"].float().cpu().numpy())
        residual_gates.append(
            output["residual_gate"].float().mean(dim=-1).cpu().numpy()
        )
        view_gates.append(output["view_gate"].float().mean(dim=-1).cpu().numpy())
    return (
        np.concatenate(logits),
        np.concatenate(residual_gates),
        np.concatenate(view_gates),
    )


@torch.no_grad()
def reconstruct_model21_oof(
    labels: np.ndarray,
    groups: np.ndarray,
    raw_cached: dict[str, torch.Tensor],
    artifact: dict[str, Any],
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
    if tuple(artifact.get("actions", ())) != tuple(ACTIONS):
        raise ValueError("Experiment-21 action order mismatch")
    states = artifact.get("model_states", [])
    if len(states) < 2:
        raise ValueError("Experiment-21 validation artifact has no cross-fit members")
    settings = artifact["settings"]
    seed = int(settings.get("seed", 42))
    fold_ids, splits = r21.fold_splits(labels, groups, len(states), seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw_features = {
        name: raw_cached[name].to(device)
        for name in ("fusion", "events", "event_roles", "event_mask", "base_logits")
    }
    oof = raw_cached["base_logits"].float().numpy()
    gate_means = []
    for fold, ((_, valid_rows), state) in enumerate(zip(splits, states, strict=True), start=1):
        model = r21.restore_model(state, settings).to(device).eval()
        logits, gates = r21.predict_adapter(
            model, raw_features, valid_rows, batch_size
        )
        oof[valid_rows] = logits
        gate_means.append(float(gates.mean()))
        print(
            f"base21_oof_fold={fold}/{len(states)} valid={len(valid_rows):,} "
            f"mean_gate={gates.mean():.4f}"
        )
        del model
    protected = tuple(int(value) for value in settings["protected_indices"])
    oof = r21.apply_active_bias(
        oof,
        raw_cached["base_logits"].float().numpy(),
        np.asarray(artifact["class_bias"], dtype=np.float32),
        protected,
    )
    print(
        f"base21_oof_reconstructed macro_f1={r21.fixed_macro_f1(labels, oof.argmax(axis=1)):.6f} "
        f"mean_gate={np.mean(gate_means):.4f}"
    )
    del raw_features
    return oof, fold_ids, splits


def settings_from_args(
    args: argparse.Namespace,
    raw_metadata: dict[str, Any],
    norm_metadata: dict[str, Any],
) -> dict[str, Any]:
    raw_dim = int(raw_metadata["fusion_dim"])
    norm_dim = int(norm_metadata["fusion_dim"])
    if raw_dim != norm_dim:
        raise ValueError(f"Raw/normalized fusion dimensions differ: {raw_dim} != {norm_dim}")
    protected_indices = tuple(ACTION_TO_LABEL[action] for action in args.protected_actions)
    return {
        "fusion_dim": raw_dim,
        "view_dim": args.view_dim,
        "dropout": args.dropout,
        "protected_actions": list(args.protected_actions),
        "protected_indices": list(protected_indices),
        "normalized_max_length": args.normalized_max_length,
        "normalization_version": NORMALIZATION_VERSION,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "label_smoothing": args.label_smoothing,
        "class_weight": args.class_weight,
        "normalized_aux_weight": args.normalized_aux_weight,
        "inspect_loss_weight": args.inspect_loss_weight,
        "distill_weight": args.distill_weight,
        "seed": args.seed,
    }


def validate(args: argparse.Namespace) -> None:
    started = time.monotonic()
    samples, labels, groups = r21.load_training_rows(args.data_dir, args.limit)
    raw_metadata = r21.validate_cache(samples, args.raw_cache)
    norm_metadata = validate_normalized_cache(samples, args)
    raw_cached = load_file(args.raw_cache, device="cpu")
    norm_cached = load_file(args.norm_cache, device="cpu")
    base21_artifact = joblib.load(args.base21_validation)
    base21_logits, fold_ids, splits = reconstruct_model21_oof(
        labels,
        groups,
        raw_cached,
        base21_artifact,
        args.inference_batch_size,
    )
    if len(splits) != args.folds:
        raise ValueError(
            f"--folds={args.folds} does not match experiment-21 members={len(splits)}"
        )
    if int(base21_artifact["settings"].get("seed", 42)) != args.seed:
        raise ValueError("Experiment-23 seed must match experiment-21 cross-fit seed")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    features = {
        "raw_fusion": raw_cached["fusion"].to(device),
        "norm_fusion": norm_cached["norm_fusion"].to(device),
        "norm_logits": norm_cached["norm_logits"].to(device),
        "base_logits": torch.from_numpy(base21_logits).to(device),
    }
    label_tensor = torch.from_numpy(labels).to(device)
    settings = settings_from_args(args, raw_metadata, norm_metadata)
    normalized_standalone = r21.fixed_macro_f1(
        labels, norm_cached["norm_logits"].float().numpy().argmax(axis=1)
    )
    print(f"normalized_standalone_macro_f1={normalized_standalone:.6f}")

    oof_logits = base21_logits.copy()
    model_states: list[dict[str, torch.Tensor]] = []
    residual_gate_means: list[float] = []
    view_gate_means: list[float] = []
    for fold, (train_rows, valid_rows) in enumerate(splits, start=1):
        model = train_fold_model(
            features,
            label_tensor,
            train_rows,
            settings,
            args,
            args.seed + fold * 1000,
        )
        logits, residual_gates, view_gates = predict_adapter(
            model, features, valid_rows, args.inference_batch_size
        )
        oof_logits[valid_rows] = logits
        model_states.append(export_model(model))
        residual_gate_means.append(float(residual_gates.mean()))
        view_gate_means.append(float(view_gates.mean()))
        print(
            f"dual_oof_fold={fold}/{len(splits)} train={len(train_rows):,} "
            f"valid={len(valid_rows):,} residual_gate={residual_gates.mean():.4f} "
            f"view_gate={view_gates.mean():.4f}"
        )
        del model

    raw_summary = r21.evaluation_summary(labels, base21_logits, oof_logits, fold_ids)
    print(
        f"uncalibrated_dual_delta={raw_summary['delta_macro_f1']:+.6f} "
        f"changes={raw_summary['changes']} fixed={raw_summary['fixed']} "
        f"broken={raw_summary['broken']}"
    )
    bias, _ = r21.tune_bias(
        oof_logits,
        base21_logits,
        labels,
        tuple(settings["protected_indices"]),
        args,
    )
    calibrated = r21.apply_active_bias(
        oof_logits,
        base21_logits,
        bias,
        tuple(settings["protected_indices"]),
    )
    summary = r21.evaluation_summary(labels, base21_logits, calibrated, fold_ids)
    approved = bool(
        summary["delta_macro_f1"] >= args.min_oof_gain
        and summary["positive_folds"] >= args.required_positive_folds
        and summary["fixed"] > summary["broken"]
    )
    r21.print_summary(summary)
    print(
        f"mean_residual_gate={np.mean(residual_gate_means):.4f} "
        f"mean_view_gate={np.mean(view_gate_means):.4f} "
        f"class_bias={bias.round(3).tolist()}"
    )
    print(
        f"quality_gate={'PASS' if approved else 'FAIL'} "
        f"required_delta={args.min_oof_gain:.6f}"
    )
    artifact = {
        "schema_version": 1,
        "experiment": "23_shared_encoder_normalized_dual_view_residual",
        "actions": ACTIONS,
        "approved": approved,
        "trained_on_full": False,
        "limited": args.limit is not None,
        "base_experiment": 21,
        "settings": settings,
        "model_states": model_states,
        "class_bias": bias,
        "normalized_standalone_macro_f1": normalized_standalone,
        "oof_uncalibrated": raw_summary,
        "oof": summary,
    }
    args.validation_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, args.validation_out, compress=3)
    metrics = {**artifact, "model_states": f"{len(model_states)} fold models"}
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
        raise RuntimeError("A LIMIT validation artifact cannot be promoted")
    if not artifact.get("approved", False) and not args.allow_unapproved:
        raise RuntimeError(
            "Experiment 23 did not pass its OOF gate. Set ALLOW_UNAPPROVED_23=1 "
            "only for a diagnostic submission."
        )
    if tuple(artifact.get("actions", ())) != tuple(ACTIONS):
        raise ValueError("Action order mismatch")
    artifact["trained_on_full"] = True
    artifact["training_strategy"] = "five_session_crossfit_dual_view_ensemble"
    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, args.model_out, compress=3)
    print(
        f"model_promoted={args.model_out} members={len(artifact['model_states'])} "
        f"approved={artifact['approved']}"
    )


@torch.no_grad()
def ensemble_dual_logits(
    features: dict[str, torch.Tensor],
    artifact: dict[str, Any],
    batch_size: int,
) -> np.ndarray:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_features = {name: tensor.to(device) for name, tensor in features.items()}
    rows = np.arange(len(features["raw_fusion"]))
    member_logits = []
    for state in artifact["model_states"]:
        model = restore_model(state, artifact["settings"]).to(device).eval()
        logits, _, _ = predict_adapter(model, device_features, rows, batch_size)
        member_logits.append(logits)
        del model
    averaged = np.mean(member_logits, axis=0, dtype=np.float32)
    base_logits = features["base_logits"].float().numpy()
    return r21.apply_active_bias(
        averaged,
        base_logits,
        np.asarray(artifact["class_bias"], dtype=np.float32),
        tuple(artifact["settings"]["protected_indices"]),
    )


def write_submission(args: argparse.Namespace) -> None:
    artifact = joblib.load(args.model_out)
    base21_artifact = joblib.load(args.base21_model)
    if not artifact.get("trained_on_full", False):
        raise ValueError("Prediction requires a promoted experiment-23 artifact")
    if not base21_artifact.get("trained_on_full", False):
        raise ValueError("Prediction requires a promoted experiment-21 artifact")
    if artifact["settings"].get("normalization_version") != NORMALIZATION_VERSION:
        raise ValueError("Experiment-23 normalization version mismatch")
    samples = load_jsonl(args.data_dir / "test.jsonl")
    raw_features = r21.extract_features(
        samples,
        args.base_model_dir,
        args.head_dir,
        args.extract_batch_size,
        int(base21_artifact["settings"]["max_events"]),
        base21_artifact["settings"].get("correction_weight_override"),
    )
    base21_logits = r21.ensemble_logits(
        raw_features, base21_artifact, args.inference_batch_size
    )
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    normalized = extract_normalized_features(
        samples,
        args.base_model_dir,
        args.extract_batch_size,
        int(artifact["settings"]["normalized_max_length"]),
    )
    features = {
        "raw_fusion": raw_features["fusion"],
        "norm_fusion": normalized["norm_fusion"],
        "norm_logits": normalized["norm_logits"],
        "base_logits": torch.from_numpy(base21_logits),
    }
    logits = ensemble_dual_logits(features, artifact, args.inference_batch_size)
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
    parser.add_argument(
        "--base-model-dir", type=Path, default=Path("./artifacts/mdeberta_08_recency")
    )
    parser.add_argument(
        "--head-dir", type=Path, default=Path("./artifacts/mdeberta_11_cached_reuse")
    )
    parser.add_argument(
        "--raw-cache",
        type=Path,
        default=Path("./artifacts/cache/attention_residual_21.safetensors"),
    )
    parser.add_argument(
        "--norm-cache",
        type=Path,
        default=Path("./artifacts/cache/dual_view_23_normalized.safetensors"),
    )
    parser.add_argument(
        "--base21-validation",
        type=Path,
        default=Path("./artifacts/attention_residual_21_validation.joblib"),
    )
    parser.add_argument(
        "--base21-model",
        type=Path,
        default=Path("./artifacts/attention_residual_21_full.joblib"),
    )
    parser.add_argument(
        "--validation-out",
        type=Path,
        default=Path("./artifacts/dual_view_23_validation.joblib"),
    )
    parser.add_argument(
        "--model-out", type=Path, default=Path("./artifacts/dual_view_23_full.joblib")
    )
    parser.add_argument(
        "--submission-out",
        type=Path,
        default=Path("./output/dual_view_23_submission.csv"),
    )
    parser.add_argument("--normalized-max-length", type=int, default=192)
    parser.add_argument("--extract-batch-size", type=int, default=16)
    parser.add_argument("--view-dim", type=int, default=192)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--required-positive-folds", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--inference-batch-size", type=int, default=2048)
    parser.add_argument("--learning-rate", type=float, default=8e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--label-smoothing", type=float, default=0.02)
    parser.add_argument(
        "--class-weight",
        choices=("none", "balanced", "sqrt_balanced"),
        default="sqrt_balanced",
    )
    parser.add_argument("--normalized-aux-weight", type=float, default=0.20)
    parser.add_argument("--inspect-loss-weight", type=float, default=0.30)
    parser.add_argument("--distill-weight", type=float, default=0.08)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument(
        "--protected-actions", default="edit_file,write_file,respond_only"
    )
    parser.add_argument("--calibration-rounds", type=int, default=2)
    parser.add_argument("--calibration-max-abs", type=float, default=0.2)
    parser.add_argument("--calibration-step", type=float, default=0.05)
    parser.add_argument("--min-oof-gain", type=float, default=0.002)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-epochs", type=int, default=2)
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
    if args.view_dim % 4:
        raise ValueError("--view-dim must be divisible by 4")
    if args.folds < 2 or not 1 <= args.required_positive_folds <= args.folds:
        raise ValueError("Invalid fold stability settings")


def main() -> None:
    args = parse_args()
    validate_args(args)
    if args.mode == "cache":
        samples = load_jsonl(args.data_dir / "train.jsonl", limit=args.limit)
        features = extract_normalized_features(
            samples,
            args.base_model_dir,
            args.extract_batch_size,
            args.normalized_max_length,
        )
        write_normalized_cache(samples, features, args)
    elif args.mode == "validate":
        validate(args)
    elif args.mode == "train-full":
        promote(args)
    else:
        write_submission(args)


if __name__ == "__main__":
    main()
