"""Experiment 11: reuse experiment 08 with cached fusion vectors.

The expensive mDeBERTa encoder and experiment-08 multimodal branches are
never updated.  Their fusion vectors are extracted once, stored as float16,
and reused while a small Macro-F1-oriented residual head is trained.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from mdeberta_06_multimodal import (
    ACTIONS,
    ACTION_GROUPS,
    ACTION_TO_LABEL,
    ActionDataset,
    LABEL_TO_GROUP,
    amp_settings,
    batch_to_device,
    load_artifact,
    load_jsonl,
    load_labels,
    make_collate,
    model_inputs,
    session_id,
    set_seed,
    unpack_model_output,
)


class CachedMacroHead(nn.Module):
    """A small residual classifier whose zero initialization reproduces model 08."""

    def __init__(self, fusion_dim: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.fusion_dim = fusion_dim
        self.base_log_scale = nn.Parameter(torch.zeros(len(ACTIONS)))
        self.base_bias = nn.Parameter(torch.zeros(len(ACTIONS)))
        self.residual_head = nn.Sequential(
            nn.LayerNorm(fusion_dim),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, 192),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(192, len(ACTIONS)),
        )
        self.ovr_head = nn.Sequential(
            nn.LayerNorm(fusion_dim),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, len(ACTIONS)),
        )
        self.group_head = nn.Sequential(
            nn.LayerNorm(fusion_dim),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, len(ACTION_GROUPS)),
        )
        self.residual_gate_logits = nn.Parameter(torch.full((len(ACTIONS),), -2.0))
        self.ovr_gate_logits = nn.Parameter(torch.full((len(ACTIONS),), -2.0))
        nn.init.zeros_(self.residual_head[-1].weight)
        nn.init.zeros_(self.residual_head[-1].bias)
        nn.init.zeros_(self.ovr_head[-1].weight)
        nn.init.zeros_(self.ovr_head[-1].bias)

    def forward(
        self, fusion: torch.Tensor, base_logits: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        residual = self.residual_head(fusion)
        ovr = self.ovr_head(fusion)
        scaled_base = base_logits * self.base_log_scale.clamp(-0.35, 0.35).exp()
        scaled_base = scaled_base + self.base_bias
        centered_ovr = ovr - ovr.mean(dim=-1, keepdim=True)
        residual_gate = torch.sigmoid(self.residual_gate_logits)
        ovr_gate = torch.sigmoid(self.ovr_gate_logits)
        logits = (
            scaled_base
            + residual_gate.unsqueeze(0) * residual
            + ovr_gate.unsqueeze(0) * centered_ovr
        )
        return {
            "logits": logits,
            "ovr_logits": ovr,
            "group_logits": self.group_head(fusion),
            "residual": residual,
            "residual_gate": residual_gate,
            "ovr_gate": ovr_gate,
        }


class FusionCapture:
    """Capture the input to experiment 08's classifier without changing it."""

    def __init__(self) -> None:
        self.value: torch.Tensor | None = None

    def __call__(self, _module: nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
        self.value = inputs[0]


def ids_digest(samples: list[dict[str, Any]]) -> str:
    payload = "\n".join(str(sample.get("id", "")) for sample in samples)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@torch.no_grad()
def create_fusion_cache(
    samples: list[dict[str, Any]],
    labels: np.ndarray,
    base_model_dir: Path,
    cache_path: Path,
    batch_size: int,
    precision: str,
    num_workers: int,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        print("WARNING: fusion cache extraction is much faster with a CUDA GPU")
    model, tokenizer, config = load_artifact(base_model_dir, device)
    loader = DataLoader(
        ActionDataset(samples, labels, config["feature_config"]),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=make_collate(tokenizer, int(config["max_length"])),
    )
    capture = FusionCapture()
    handle = model.classifier.register_forward_pre_hook(capture)
    use_amp, amp_dtype = amp_settings(device, precision)
    fusion_rows: list[torch.Tensor] = []
    logit_rows: list[torch.Tensor] = []
    label_rows: list[torch.Tensor] = []
    started = time.monotonic()
    try:
        for step, batch in enumerate(loader, start=1):
            batch = batch_to_device(batch, device)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                raw_output = model(**model_inputs(batch))
            base_logits, _ = unpack_model_output(raw_output)
            if capture.value is None:
                raise RuntimeError("Failed to capture experiment-08 fusion vectors")
            fusion_rows.append(capture.value.detach().to(device="cpu", dtype=torch.float16))
            logit_rows.append(base_logits.detach().to(device="cpu", dtype=torch.float16))
            label_rows.append(batch["labels"].detach().cpu())
            if step % 100 == 0 or step == len(loader):
                elapsed = time.monotonic() - started
                eta = elapsed / step * (len(loader) - step)
                print(
                    f"cache_step={step}/{len(loader)} elapsed_min={elapsed/60:.1f} "
                    f"eta_min={eta/60:.1f}"
                )
    finally:
        handle.remove()

    tensors = {
        "fusion": torch.cat(fusion_rows).contiguous(),
        "base_logits": torch.cat(logit_rows).contiguous(),
        "labels": torch.cat(label_rows).to(torch.int64).contiguous(),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, cache_path)
    metadata = {
        "rows": len(samples),
        "ids_sha256": ids_digest(samples),
        "fusion_dim": int(tensors["fusion"].shape[1]),
        "base_model_dir": str(base_model_dir),
        "base_model_bytes": (base_model_dir / "model.safetensors").stat().st_size,
        "base_experiment": config.get("experiment", "unknown"),
        "max_length": int(config["max_length"]),
    }
    cache_path.with_suffix(".json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    size_mb = cache_path.stat().st_size / (1024 * 1024)
    print(f"fusion_cache_saved={cache_path} rows={len(samples):,} size_mb={size_mb:.1f}")


def ensure_cache(
    samples: list[dict[str, Any]], labels: np.ndarray, args: argparse.Namespace
) -> None:
    metadata_path = args.cache_path.with_suffix(".json")
    valid = False
    if args.cache_path.is_file() and metadata_path.is_file() and not args.refresh_cache:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        valid = (
            int(metadata.get("rows", -1)) == len(samples)
            and metadata.get("ids_sha256") == ids_digest(samples)
            and int(metadata.get("base_model_bytes", -1))
            == (args.base_model_dir / "model.safetensors").stat().st_size
        )
        if not valid:
            raise ValueError(
                "Existing cache does not match this dataset. Use --refresh-cache or a new cache path."
            )
    if valid:
        print(f"fusion_cache_reused={args.cache_path} rows={len(samples):,}")
        return
    create_fusion_cache(
        samples,
        labels,
        args.base_model_dir,
        args.cache_path,
        args.extract_batch_size,
        args.precision,
        args.num_workers,
    )


def class_weights(labels: torch.Tensor, mode: str) -> torch.Tensor | None:
    if mode == "none":
        return None
    counts = torch.bincount(labels, minlength=len(ACTIONS)).float().clamp_min(1.0)
    if mode == "balanced":
        weights = counts.reciprocal()
    elif mode == "sqrt_balanced":
        weights = counts.rsqrt()
    else:
        raise ValueError(f"Unknown class-weight mode: {mode}")
    return weights / weights.mean()


def focal_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    weights: torch.Tensor | None,
    gamma: float,
    smoothing: float,
) -> torch.Tensor:
    ce = nn.functional.cross_entropy(
        logits, labels, reduction="none", label_smoothing=smoothing
    )
    probability = torch.softmax(logits, dim=-1).gather(1, labels[:, None]).squeeze(1)
    loss = ce * (1.0 - probability).pow(gamma)
    if weights is not None:
        sample_weights = weights[labels]
        return (loss * sample_weights).sum() / sample_weights.sum().clamp_min(1e-8)
    return loss.mean()


def asymmetric_ovr_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    positive_weights: torch.Tensor,
    gamma_positive: float,
    gamma_negative: float,
    clip: float,
) -> torch.Tensor:
    targets = nn.functional.one_hot(labels, len(ACTIONS)).to(logits.dtype)
    positive = torch.sigmoid(logits).clamp(1e-7, 1.0 - 1e-7)
    negative = 1.0 - positive
    if clip > 0:
        negative = (negative + clip).clamp(max=1.0)
    positive_loss = (
        targets
        * torch.log(positive)
        * (1.0 - positive).pow(gamma_positive)
        * positive_weights.unsqueeze(0)
    )
    negative_loss = (
        (1.0 - targets)
        * torch.log(negative.clamp_min(1e-7))
        * (1.0 - negative).pow(gamma_negative)
    )
    return -(positive_loss + negative_loss).sum(dim=-1).mean()


def macro_f1(logits: np.ndarray, labels: np.ndarray, bias: np.ndarray) -> float:
    predictions = (logits + bias[None, :]).argmax(axis=1)
    return float(
        f1_score(
            labels,
            predictions,
            labels=np.arange(len(ACTIONS)),
            average="macro",
            zero_division=0,
        )
    )


def optimize_bias(
    logits: np.ndarray, labels: np.ndarray, rounds: int, max_abs: float, step: float
) -> tuple[np.ndarray, float]:
    bias = np.zeros(len(ACTIONS), dtype=np.float32)
    best = macro_f1(logits, labels, bias)
    candidates = np.arange(-max_abs, max_abs + step * 0.5, step, dtype=np.float32)
    for _ in range(rounds):
        changed = False
        for class_index in range(len(ACTIONS)):
            original = float(bias[class_index])
            best_value = original
            for value in candidates:
                bias[class_index] = value
                score = macro_f1(logits, labels, bias)
                if score > best:
                    best = score
                    best_value = float(value)
            bias[class_index] = best_value
            changed |= best_value != original
        if not changed:
            break
    bias -= bias.mean()
    return bias, macro_f1(logits, labels, bias)


def positive_weights(labels: torch.Tensor, cap: float) -> torch.Tensor:
    counts = torch.bincount(labels, minlength=len(ACTIONS)).float()
    negatives = len(labels) - counts
    values = torch.sqrt(negatives / counts.clamp_min(1.0))
    return values.clamp(1.0, cap)


def cached_loader(
    fusion: torch.Tensor,
    base_logits: torch.Tensor,
    labels: torch.Tensor,
    indices: np.ndarray,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    index = torch.as_tensor(indices, dtype=torch.long)
    dataset = TensorDataset(fusion[index], base_logits[index], labels[index])
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0)


def loss_for_batch(
    output: dict[str, torch.Tensor],
    base_logits: torch.Tensor,
    labels: torch.Tensor,
    weights: torch.Tensor | None,
    pos_weights: torch.Tensor,
    args: argparse.Namespace,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    action = focal_loss(
        output["logits"], labels, weights, args.focal_gamma, args.label_smoothing
    )
    ovr = asymmetric_ovr_loss(
        output["ovr_logits"],
        labels,
        pos_weights,
        args.asl_gamma_positive,
        args.asl_gamma_negative,
        args.asl_clip,
    )
    group = nn.functional.cross_entropy(
        output["group_logits"], LABEL_TO_GROUP.to(labels.device)[labels]
    )
    distill = nn.functional.kl_div(
        nn.functional.log_softmax(output["logits"], dim=-1),
        nn.functional.softmax(base_logits.detach(), dim=-1),
        reduction="batchmean",
    )
    residual = output["residual"].square().mean()
    total = (
        action
        + args.ovr_loss_weight * ovr
        + args.group_loss_weight * group
        + args.distill_weight * distill
        + args.residual_penalty * residual
    )
    return total, {
        "action": action,
        "ovr": ovr,
        "group": group,
        "distill": distill,
    }


@torch.no_grad()
def collect_head_logits(
    model: CachedMacroHead, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    logits: list[np.ndarray] = []
    base_rows: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    for fusion, base_logits, batch_labels in loader:
        output = model(
            fusion.to(device=device, dtype=torch.float32),
            base_logits.to(device=device, dtype=torch.float32),
        )
        logits.append(output["logits"].cpu().numpy())
        base_rows.append(base_logits.numpy().astype(np.float32, copy=False))
        labels.append(batch_labels.numpy())
    return np.concatenate(logits), np.concatenate(base_rows), np.concatenate(labels)


def train_cached_head(
    fusion: torch.Tensor,
    base_logits: torch.Tensor,
    labels: torch.Tensor,
    train_indices: np.ndarray,
    valid_indices: np.ndarray | None,
    epochs: int,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], np.ndarray, int, float, float]:
    set_seed(args.seed)
    model = CachedMacroHead(int(fusion.shape[1]), args.dropout).to(device)
    train_loader = cached_loader(
        fusion, base_logits, labels, train_indices, args.head_batch_size, True
    )
    valid_loader = (
        cached_loader(
            fusion, base_logits, labels, valid_indices, args.eval_batch_size, False
        )
        if valid_indices is not None
        else None
    )
    train_labels = labels[torch.as_tensor(train_indices)]
    weights = class_weights(train_labels, args.class_weight)
    if weights is not None:
        weights = weights.to(device)
    pos_weights = positive_weights(train_labels, args.positive_weight_cap).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.head_lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    best_score = -1.0
    best_epoch = epochs
    best_bias = np.zeros(len(ACTIONS), dtype=np.float32)
    best_correction_weight = 1.0
    best_state: dict[str, torch.Tensor] | None = None
    stale_epochs = 0
    started = time.monotonic()
    for epoch in range(1, epochs + 1):
        model.train()
        totals = {name: 0.0 for name in ("loss", "action", "ovr", "group", "distill")}
        for fusion_batch, base_batch, label_batch in train_loader:
            fusion_batch = fusion_batch.to(device=device, dtype=torch.float32)
            base_batch = base_batch.to(device=device, dtype=torch.float32)
            label_batch = label_batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            output = model(fusion_batch, base_batch)
            loss, parts = loss_for_batch(
                output, base_batch, label_batch, weights, pos_weights, args
            )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            totals["loss"] += float(loss.detach())
            for name, value in parts.items():
                totals[name] += float(value.detach())
        scheduler.step()
        count = max(1, len(train_loader))
        elapsed = (time.monotonic() - started) / 60
        message = (
            f"epoch={epoch}/{epochs} loss={totals['loss']/count:.5f} "
            f"action={totals['action']/count:.5f} ovr={totals['ovr']/count:.5f} "
            f"group={totals['group']/count:.5f} distill={totals['distill']/count:.5f} "
            f"elapsed_min={elapsed:.1f}"
        )
        if valid_loader is None:
            print(message)
            continue
        validation_logits, validation_base, validation_labels = collect_head_logits(
            model, valid_loader, device
        )
        raw_score = macro_f1(
            validation_logits,
            validation_labels,
            np.zeros(len(ACTIONS), dtype=np.float32),
        )
        base_score = macro_f1(
            validation_base,
            validation_labels,
            np.zeros(len(ACTIONS), dtype=np.float32),
        )
        calibrated_score = -1.0
        correction_weight = 1.0
        bias = np.zeros(len(ACTIONS), dtype=np.float32)
        for candidate in args.correction_grid:
            corrected = validation_base + candidate * (validation_logits - validation_base)
            candidate_bias, candidate_score = optimize_bias(
                corrected,
                validation_labels,
                args.calibration_rounds,
                args.calibration_max_abs,
                args.calibration_step,
            )
            if candidate_score > calibrated_score:
                calibrated_score = candidate_score
                correction_weight = candidate
                bias = candidate_bias
        corrected = validation_base + correction_weight * (
            validation_logits - validation_base
        )
        predictions = (corrected + bias[None, :]).argmax(axis=1)
        accuracy = accuracy_score(validation_labels, predictions)
        print(
            message
            + f" base_macro_f1={base_score:.6f} raw_macro_f1={raw_score:.6f}"
            + f" calibrated_macro_f1={calibrated_score:.6f}"
            + f" correction_weight={correction_weight:.2f} accuracy={accuracy:.6f}"
        )
        if calibrated_score > best_score + args.min_delta:
            best_score = calibrated_score
            best_epoch = epoch
            best_bias = bias
            best_correction_weight = correction_weight
            best_state = {
                name: value.detach().cpu().clone() for name, value in model.state_dict().items()
            }
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                print(f"early_stopping epoch={epoch} best_epoch={best_epoch}")
                break
    if best_state is None:
        best_state = {
            name: value.detach().cpu().clone() for name, value in model.state_dict().items()
        }
        best_score = float("nan")
    return best_state, best_bias, best_epoch, best_score, best_correction_weight


def save_head(
    state: dict[str, torch.Tensor],
    fusion_dim: int,
    bias: np.ndarray,
    best_epoch: int,
    validation_macro_f1: float,
    correction_weight: float,
    args: argparse.Namespace,
) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_file(
        {name: value.contiguous() for name, value in state.items()},
        args.output_dir / "head.safetensors",
    )
    config = {
        "experiment": "11_cached_reuse_08",
        "actions": ACTIONS,
        "fusion_dim": fusion_dim,
        "dropout": args.dropout,
        "class_bias": bias.tolist(),
        "best_epoch": best_epoch,
        "validation_macro_f1": validation_macro_f1,
        "correction_weight": correction_weight,
        "base_artifact": "mdeberta_08_recency",
    }
    (args.output_dir / "cached_head_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"head_saved={args.output_dir} best_epoch={best_epoch} "
        f"validation_macro_f1={validation_macro_f1:.6f} "
        f"correction_weight={correction_weight:.2f}"
    )


def load_head(head_dir: Path, device: torch.device) -> tuple[CachedMacroHead, dict[str, Any]]:
    config = json.loads(
        (head_dir / "cached_head_config.json").read_text(encoding="utf-8")
    )
    model = CachedMacroHead(int(config["fusion_dim"]), float(config["dropout"]))
    model.load_state_dict(load_file(head_dir / "head.safetensors", device="cpu"), strict=True)
    model.to(device).eval()
    return model, config


@torch.no_grad()
def predict_probabilities(
    samples: list[dict[str, Any]],
    base_model_dir: Path,
    head_dir: Path,
    batch_size: int,
    correction_weight_override: float | None = None,
) -> np.ndarray:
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
    capture = FusionCapture()
    handle = base_model.classifier.register_forward_pre_hook(capture)
    bias = torch.tensor(head_config["class_bias"], device=device, dtype=torch.float32)
    correction_weight = (
        float(head_config.get("correction_weight", 1.0))
        if correction_weight_override is None
        else correction_weight_override
    )
    rows: list[np.ndarray] = []
    try:
        for batch in loader:
            batch = batch_to_device(batch, device)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                raw_output = base_model(**model_inputs(batch))
            base_logits, _ = unpack_model_output(raw_output)
            if capture.value is None:
                raise RuntimeError("Failed to capture experiment-08 fusion vectors")
            base_logits = base_logits.float()
            output = head(capture.value.float(), base_logits)
            corrected = base_logits + correction_weight * (
                output["logits"] - base_logits
            )
            rows.append(torch.softmax(corrected + bias, dim=-1).cpu().numpy())
    finally:
        handle.remove()
    return np.concatenate(rows)


def write_submission(
    data_dir: Path, base_model_dir: Path, head_dir: Path, output_path: Path, batch_size: int
) -> None:
    samples = load_jsonl(data_dir / "test.jsonl")
    probabilities = predict_probabilities(samples, base_model_dir, head_dir, batch_size)
    prediction_map = {
        str(sample.get("id", "")): ACTIONS[index]
        for sample, index in zip(samples, probabilities.argmax(axis=1), strict=True)
    }
    with (data_dir / "sample_submission.csv").open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["id", "action"])
        writer.writeheader()
        for row in rows:
            writer.writerow({"id": row["id"], "action": prediction_map[row["id"]]})
    print(f"submission_saved={output_path} rows={len(rows):,}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("cache", "validate", "train-full", "predict"), default="train-full")
    parser.add_argument("--data-dir", type=Path, default=Path("./data"))
    parser.add_argument("--base-model-dir", type=Path, required=True)
    parser.add_argument("--cache-path", type=Path, default=Path("./artifacts/fusion_cache_08.safetensors"))
    parser.add_argument("--output-dir", type=Path, default=Path("./artifacts/mdeberta_11_cached_reuse"))
    parser.add_argument("--submission-out", type=Path, default=Path("./output/mdeberta_11.csv"))
    parser.add_argument("--refresh-cache", action="store_true")
    parser.add_argument("--extract-batch-size", type=int, default=8)
    parser.add_argument("--head-batch-size", type=int, default=1024)
    parser.add_argument("--eval-batch-size", type=int, default=2048)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--head-lr", type=float, default=8e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--class-weight", choices=("none", "balanced", "sqrt_balanced"), default="sqrt_balanced")
    parser.add_argument("--focal-gamma", type=float, default=1.5)
    parser.add_argument("--label-smoothing", type=float, default=0.03)
    parser.add_argument("--ovr-loss-weight", type=float, default=0.35)
    parser.add_argument("--group-loss-weight", type=float, default=0.1)
    parser.add_argument("--distill-weight", type=float, default=0.05)
    parser.add_argument("--residual-penalty", type=float, default=1e-3)
    parser.add_argument("--positive-weight-cap", type=float, default=5.0)
    parser.add_argument("--asl-gamma-positive", type=float, default=1.0)
    parser.add_argument("--asl-gamma-negative", type=float, default=4.0)
    parser.add_argument("--asl-clip", type=float, default=0.05)
    parser.add_argument("--valid-size", type=float, default=0.2)
    parser.add_argument(
        "--validation-ids",
        type=Path,
        default=None,
        help="Optional fixed validation ids for cached-head selection.",
    )
    parser.add_argument(
        "--exclude-ids",
        type=Path,
        default=None,
        help="Optional ids excluded from both cached-head train and validation.",
    )
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--calibration-rounds", type=int, default=2)
    parser.add_argument("--calibration-max-abs", type=float, default=0.6)
    parser.add_argument("--calibration-step", type=float, default=0.1)
    parser.add_argument("--correction-grid", default="0.0,0.25,0.5,0.75,1.0,1.25")
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--precision", choices=("fp16", "bf16", "fp32", "auto"), default="fp16")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.correction_grid = tuple(
        float(value.strip()) for value in args.correction_grid.split(",") if value.strip()
    )
    if not args.correction_grid or any(value < 0 for value in args.correction_grid):
        raise ValueError("--correction-grid must contain non-negative numbers")
    set_seed(args.seed)
    if args.mode == "predict":
        write_submission(
            args.data_dir,
            args.base_model_dir,
            args.output_dir,
            args.submission_out,
            args.extract_batch_size,
        )
        return
    samples = load_jsonl(args.data_dir / "train.jsonl", limit=args.limit)
    label_map = load_labels(args.data_dir / "train_labels.csv")
    labels_np = np.asarray(
        [ACTION_TO_LABEL[label_map[str(sample.get("id", ""))]] for sample in samples],
        dtype=np.int64,
    )
    ensure_cache(samples, labels_np, args)
    if args.mode == "cache":
        return
    cached = load_file(args.cache_path, device="cpu")
    fusion = cached["fusion"]
    base_logits = cached["base_logits"]
    labels = cached["labels"].long()
    groups = np.asarray([session_id(str(sample.get("id", ""))) for sample in samples])
    sample_ids = [str(sample.get("id", "")) for sample in samples]
    if args.validation_ids is not None:
        validation_ids = {
            line.strip()
            for line in args.validation_ids.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        excluded_ids = (
            {
                line.strip()
                for line in args.exclude_ids.read_text(encoding="utf-8").splitlines()
                if line.strip()
            }
            if args.exclude_ids is not None
            else set()
        )
        unknown = (validation_ids | excluded_ids) - set(sample_ids)
        if unknown:
            raise ValueError(
                f"Fixed cached-head manifests contain {len(unknown)} unknown ids"
            )
        overlap = validation_ids & excluded_ids
        if overlap:
            raise ValueError(
                f"Validation and exclusion manifests overlap on {len(overlap)} ids"
            )
        valid_mask = np.asarray([sample_id in validation_ids for sample_id in sample_ids])
        excluded_mask = np.asarray([sample_id in excluded_ids for sample_id in sample_ids])
        train_indices = np.flatnonzero(~valid_mask & ~excluded_mask)
        valid_indices = np.flatnonzero(valid_mask)
        if len(train_indices) == 0 or len(valid_indices) == 0:
            raise ValueError("Fixed cached-head manifests produced an empty split")
        print(
            f"fixed_cached_head_split train={len(train_indices):,} "
            f"valid={len(valid_indices):,} excluded={int(excluded_mask.sum()):,}"
        )
    else:
        splitter = GroupShuffleSplit(
            n_splits=1, test_size=args.valid_size, random_state=args.seed
        )
        train_indices, valid_indices = next(
            splitter.split(labels_np, labels_np, groups=groups)
        )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    validation_state, bias, best_epoch, best_score, correction_weight = train_cached_head(
        fusion,
        base_logits,
        labels,
        train_indices,
        valid_indices,
        args.epochs,
        args,
        device,
    )
    if args.mode == "validate":
        save_head(
            validation_state,
            int(fusion.shape[1]),
            bias,
            best_epoch,
            best_score,
            correction_weight,
            args,
        )
        return
    print(f"refit_full epochs={best_epoch} rows={len(labels):,}")
    all_indices = np.arange(len(labels))
    full_state, _, _, _, _ = train_cached_head(
        fusion,
        base_logits,
        labels,
        all_indices,
        None,
        best_epoch,
        args,
        device,
    )
    save_head(
        full_state,
        int(fusion.shape[1]),
        bias,
        best_epoch,
        best_score,
        correction_weight,
        args,
    )


if __name__ == "__main__":
    main()
