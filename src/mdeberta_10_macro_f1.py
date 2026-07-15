"""Experiment 10: single-encoder Macro-F1-oriented action classifier.

This model keeps experiment 08's efficient single mDeBERTa encoder and
multimodal fusion. It adds an independent one-vs-rest head trained with
asymmetric loss and a cosine class-prototype view derived from the global
classifier weights. Small learned per-class residual gates combine all views.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit
from torch import nn
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from mdeberta_06_multimodal import (
    ACTIONS,
    ACTION_GROUPS,
    ACTION_TO_GROUP,
    ACTION_TO_LABEL,
    ActionDataset,
    LABEL_TO_GROUP,
    SPECIAL_TOKENS,
    amp_settings,
    build_feature_config,
    load_jsonl,
    load_labels,
    make_collate,
    session_id,
    set_seed,
)


class MacroF1ActionClassifier(nn.Module):
    def __init__(
        self,
        encoder: nn.Module,
        categorical_sizes: list[int],
        categorical_dims: list[int],
        num_numeric: int,
        max_actions: int,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        hidden_size = int(encoder.config.hidden_size)
        self.categorical_embeddings = nn.ModuleList(
            nn.Embedding(size, dim)
            for size, dim in zip(categorical_sizes, categorical_dims)
        )
        self.numeric_mlp = nn.Sequential(
            nn.Linear(num_numeric, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(64, 64),
        )
        self.action_embedding = nn.Embedding(len(ACTIONS) + 1, 32, padding_idx=0)
        self.action_position = nn.Embedding(max_actions, 32)
        action_layer = nn.TransformerEncoderLayer(
            d_model=32,
            nhead=4,
            dim_feedforward=128,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.action_encoder = nn.TransformerEncoder(action_layer, num_layers=1)
        fusion_dim = hidden_size + sum(categorical_dims) + 64 + 32
        self.classifier = self._make_action_head(fusion_dim, dropout)
        self.ovr_classifier = self._make_action_head(fusion_dim, dropout)
        self.group_classifier = nn.Sequential(
            nn.LayerNorm(fusion_dim),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, len(ACTION_GROUPS)),
        )
        self.ovr_gate_logits = nn.Parameter(torch.full((len(ACTIONS),), -2.0))
        self.prototype_gate_logits = nn.Parameter(torch.full((len(ACTIONS),), -3.0))
        self.prototype_scale = nn.Parameter(torch.tensor(math.log(10.0)))

    @staticmethod
    def _make_action_head(fusion_dim: int, dropout: float) -> nn.Sequential:
        return nn.Sequential(
            nn.LayerNorm(fusion_dim),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, len(ACTIONS)),
        )

    def encode_fusion(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        categorical: torch.Tensor,
        numeric: torch.Tensor,
        action_sequence: torch.Tensor,
        token_type_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        encoder_kwargs: dict[str, torch.Tensor] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if token_type_ids is not None:
            encoder_kwargs["token_type_ids"] = token_type_ids
        text_state = self.encoder(**encoder_kwargs).last_hidden_state[:, 0]
        categorical_state = torch.cat(
            [
                embedding(categorical[:, index])
                for index, embedding in enumerate(self.categorical_embeddings)
            ],
            dim=-1,
        )
        numeric_state = self.numeric_mlp(numeric)

        positions = torch.arange(action_sequence.shape[1], device=action_sequence.device).unsqueeze(0)
        action_state = self.action_embedding(action_sequence) + self.action_position(positions)
        original_padding = action_sequence.eq(0)
        safe_padding = original_padding.clone()
        safe_padding[safe_padding.all(dim=1), 0] = False
        action_state = self.action_encoder(action_state, src_key_padding_mask=safe_padding)
        valid = (~original_padding).unsqueeze(-1).to(action_state.dtype)
        action_state = (action_state * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
        return torch.cat((text_state, categorical_state, numeric_state, action_state), dim=-1)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        categorical: torch.Tensor,
        numeric: torch.Tensor,
        action_sequence: torch.Tensor,
        token_type_ids: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        fusion = self.encode_fusion(
            input_ids,
            attention_mask,
            categorical,
            numeric,
            action_sequence,
            token_type_ids,
        )
        global_hidden = self.classifier[:-1](fusion)
        global_logits = self.classifier[-1](global_hidden)
        ovr_logits = self.ovr_classifier(fusion)
        prototype_weights = nn.functional.normalize(self.classifier[-1].weight, dim=-1)
        prototype_state = nn.functional.normalize(global_hidden, dim=-1)
        prototype_scale = self.prototype_scale.exp().clamp(max=50.0)
        prototype_logits = prototype_scale * prototype_state @ prototype_weights.T

        centered_ovr = ovr_logits - ovr_logits.mean(dim=-1, keepdim=True)
        centered_prototype = prototype_logits - prototype_logits.mean(dim=-1, keepdim=True)
        ovr_gates = torch.sigmoid(self.ovr_gate_logits)
        prototype_gates = torch.sigmoid(self.prototype_gate_logits)
        logits = (
            global_logits
            + ovr_gates.unsqueeze(0) * centered_ovr
            + prototype_gates.unsqueeze(0) * centered_prototype
        )
        return {
            "logits": logits,
            "global_logits": global_logits,
            "ovr_logits": ovr_logits,
            "prototype_logits": prototype_logits,
            "group_logits": self.group_classifier(fusion),
            "ovr_gates": ovr_gates,
            "prototype_gates": prototype_gates,
        }


MODEL_INPUT_KEYS = (
    "input_ids",
    "attention_mask",
    "categorical",
    "numeric",
    "action_sequence",
    "token_type_ids",
)


def model_inputs(batch: dict[str, Any]) -> dict[str, torch.Tensor]:
    return {key: batch[key] for key in MODEL_INPUT_KEYS if key in batch}


def batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


def class_weights(labels: np.ndarray, mode: str, beta: float) -> torch.Tensor | None:
    if mode == "none":
        return None
    counts = np.bincount(labels, minlength=len(ACTIONS)).astype(np.float64)
    counts[counts == 0] = 1.0
    if mode == "balanced":
        values = 1.0 / counts
    elif mode == "sqrt_balanced":
        values = 1.0 / np.sqrt(counts)
    elif mode == "effective_number":
        values = (1.0 - beta) / (1.0 - np.power(beta, counts))
    else:
        raise ValueError(f"Unknown class-weight mode: {mode}")
    values /= values.mean()
    return torch.tensor(values, dtype=torch.float32)


def positive_weights(labels: np.ndarray, cap: float) -> torch.Tensor:
    counts = np.bincount(labels, minlength=len(ACTIONS)).astype(np.float64)
    negatives = len(labels) - counts
    weights = np.sqrt(negatives / np.maximum(counts, 1.0))
    weights = np.clip(weights, 1.0, cap)
    return torch.tensor(weights, dtype=torch.float32)


def focal_cross_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    weights: torch.Tensor | None,
    gamma: float,
    label_smoothing: float,
) -> torch.Tensor:
    log_probs = torch.log_softmax(logits, dim=-1)
    target_log_probs = log_probs.gather(1, labels.unsqueeze(1)).squeeze(1)
    nll = -(1.0 - label_smoothing) * target_log_probs - label_smoothing * log_probs.mean(dim=-1)
    modulation = (1.0 - target_log_probs.detach().exp()).pow(gamma)
    loss = modulation * nll
    if weights is None:
        return loss.mean()
    sample_weights = weights[labels]
    return (loss * sample_weights).sum() / sample_weights.sum().clamp_min(1e-8)


def asymmetric_ovr_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    pos_weights: torch.Tensor,
    gamma_positive: float,
    gamma_negative: float,
    clip: float,
) -> torch.Tensor:
    targets = nn.functional.one_hot(labels, num_classes=len(ACTIONS)).to(logits.dtype)
    positive_prob = torch.sigmoid(logits).clamp(1e-7, 1.0 - 1e-7)
    negative_prob = 1.0 - positive_prob
    if clip > 0:
        negative_prob = (negative_prob + clip).clamp(max=1.0)
    positive_loss = (
        targets
        * torch.log(positive_prob)
        * (1.0 - positive_prob).pow(gamma_positive)
        * pos_weights.unsqueeze(0)
    )
    negative_focus = (1.0 - negative_prob).pow(gamma_negative)
    negative_loss = (1.0 - targets) * torch.log(negative_prob.clamp_min(1e-7)) * negative_focus
    return -(positive_loss + negative_loss).sum(dim=-1).mean()


def compute_loss(
    output: dict[str, torch.Tensor],
    labels: torch.Tensor,
    weights: torch.Tensor | None,
    pos_weights: torch.Tensor,
    args: argparse.Namespace,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    action = focal_cross_entropy(
        output["logits"], labels, weights, args.focal_gamma, args.label_smoothing
    )
    global_aux = focal_cross_entropy(
        output["global_logits"], labels, weights, args.focal_gamma, args.label_smoothing
    )
    ovr = asymmetric_ovr_loss(
        output["ovr_logits"],
        labels,
        pos_weights,
        args.asl_gamma_positive,
        args.asl_gamma_negative,
        args.asl_clip,
    )
    prototype = nn.functional.cross_entropy(
        output["prototype_logits"],
        labels,
        weight=weights,
        label_smoothing=args.label_smoothing,
    )
    group_labels = LABEL_TO_GROUP.to(labels.device)[labels]
    group = nn.functional.cross_entropy(
        output["group_logits"], group_labels, label_smoothing=args.label_smoothing
    )
    total = (
        action
        + args.global_aux_weight * global_aux
        + args.ovr_loss_weight * ovr
        + args.prototype_loss_weight * prototype
        + args.group_loss_weight * group
    )
    return total, {
        "action": action,
        "global": global_aux,
        "ovr": ovr,
        "prototype": prototype,
        "group": group,
    }


@torch.no_grad()
def collect_logits(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits_rows: list[np.ndarray] = []
    labels_rows: list[np.ndarray] = []
    for batch in loader:
        batch = batch_to_device(batch, device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            output = model(**model_inputs(batch))
        logits_rows.append(output["logits"].float().cpu().numpy())
        labels_rows.append(batch["labels"].cpu().numpy())
    return np.concatenate(logits_rows), np.concatenate(labels_rows)


def macro_f1(logits: np.ndarray, labels: np.ndarray, bias: np.ndarray) -> float:
    return float(f1_score(labels, (logits + bias[None, :]).argmax(axis=1), average="macro"))


def optimize_class_bias(
    logits: np.ndarray,
    labels: np.ndarray,
    rounds: int,
    max_abs: float,
    step: float,
) -> tuple[np.ndarray, float]:
    bias = np.zeros(len(ACTIONS), dtype=np.float32)
    best = macro_f1(logits, labels, bias)
    candidates = np.arange(-max_abs, max_abs + 0.5 * step, step, dtype=np.float32)
    for _ in range(rounds):
        changed = False
        for action in range(len(ACTIONS)):
            original = float(bias[action])
            best_value = original
            best_action_score = best
            for value in candidates:
                bias[action] = value
                score = macro_f1(logits, labels, bias)
                if score > best_action_score:
                    best_action_score = score
                    best_value = float(value)
            bias[action] = best_value
            if best_value != original:
                best = best_action_score
                changed = True
        if not changed:
            break
    bias -= bias.mean()
    return bias, macro_f1(logits, labels, bias)


def save_artifact(
    model: MacroF1ActionClassifier,
    tokenizer: Any,
    feature_config: dict[str, Any],
    output_dir: Path,
    args: argparse.Namespace,
    class_bias: np.ndarray,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(output_dir / "tokenizer")
    model.encoder.config.save_pretrained(output_dir / "encoder_config")
    config = {
        "experiment": args.experiment_name,
        "actions": ACTIONS,
        "feature_config": feature_config,
        "max_length": args.max_length,
        "dropout": args.dropout,
        "class_bias": class_bias.tolist(),
        "class_weight": args.class_weight,
        "focal_gamma": args.focal_gamma,
        "state_dtype": "float16",
    }
    (output_dir / "macro_f1_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    state: dict[str, torch.Tensor] = {}
    for name, tensor in model.state_dict().items():
        value = tensor.detach().cpu()
        if value.is_floating_point():
            value = value.to(torch.float16)
        state[name] = value.contiguous()
    save_file(state, output_dir / "model.safetensors")
    print(f"artifact_saved={output_dir} class_bias={class_bias.round(3).tolist()}")


def load_artifact(
    model_dir: Path, device: torch.device
) -> tuple[MacroF1ActionClassifier, Any, dict[str, Any]]:
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    config = json.loads((model_dir / "macro_f1_config.json").read_text(encoding="utf-8"))
    feature_config = config["feature_config"]
    tokenizer = AutoTokenizer.from_pretrained(
        model_dir / "tokenizer", local_files_only=True, use_fast=True
    )
    encoder_config = AutoConfig.from_pretrained(
        model_dir / "encoder_config", local_files_only=True
    )
    encoder = AutoModel.from_config(encoder_config, trust_remote_code=False)
    model = MacroF1ActionClassifier(
        encoder,
        feature_config["categorical_sizes"],
        feature_config["categorical_dims"],
        len(feature_config["numeric_mean"]),
        feature_config["max_actions"],
        float(config["dropout"]),
    )
    model.load_state_dict(load_file(model_dir / "model.safetensors", device="cpu"), strict=True)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    model = model.to(device=device, dtype=dtype)
    model.eval()
    return model, tokenizer, config


def load_calibration_bias(path: Path | None) -> np.ndarray:
    if path is None:
        return np.zeros(len(ACTIONS), dtype=np.float32)
    config = json.loads((path / "macro_f1_config.json").read_text(encoding="utf-8"))
    bias = np.asarray(config.get("class_bias", [0.0] * len(ACTIONS)), dtype=np.float32)
    if bias.shape != (len(ACTIONS),):
        raise ValueError("Invalid class bias in calibration artifact")
    print(f"calibration_loaded={path} bias={bias.round(3).tolist()}")
    return bias


def build_model_and_tokenizer(
    args: argparse.Namespace,
    train_samples: list[dict[str, Any]],
) -> tuple[MacroF1ActionClassifier, Any, dict[str, Any]]:
    if args.init_artifact is not None:
        config_path = args.init_artifact / "macro_f1_config.json"
        if not config_path.exists():
            config_path = args.init_artifact / "multimodal_config.json"
        old_config = json.loads(config_path.read_text(encoding="utf-8"))
        feature_config = dict(old_config["feature_config"])
        feature_config["recent_events"] = args.recent_events
        if int(feature_config["max_actions"]) != args.max_actions:
            raise ValueError("--max-actions must match the warm-start artifact")
        tokenizer = AutoTokenizer.from_pretrained(
            args.init_artifact / "tokenizer", local_files_only=True, use_fast=True
        )
        encoder_config = AutoConfig.from_pretrained(
            args.init_artifact / "encoder_config", local_files_only=True
        )
        encoder = AutoModel.from_config(encoder_config, trust_remote_code=False)
    else:
        feature_config = build_feature_config(
            train_samples, args.recent_events, args.max_actions, True
        )
        tokenizer = AutoTokenizer.from_pretrained(
            args.model_name, use_fast=True, trust_remote_code=False
        )
        tokenizer.add_special_tokens({"additional_special_tokens": list(SPECIAL_TOKENS)})
        encoder = AutoModel.from_pretrained(
            args.model_name, trust_remote_code=False, dtype=torch.float32
        )
        encoder.resize_token_embeddings(len(tokenizer))

    model = MacroF1ActionClassifier(
        encoder,
        feature_config["categorical_sizes"],
        feature_config["categorical_dims"],
        len(feature_config["numeric_mean"]),
        feature_config["max_actions"],
        args.dropout,
    )
    if args.init_artifact is not None:
        source = load_file(args.init_artifact / "model.safetensors", device="cpu")
        target = model.state_dict()
        compatible = {
            name: tensor
            for name, tensor in source.items()
            if name in target and tuple(tensor.shape) == tuple(target[name].shape)
        }
        result = model.load_state_dict(compatible, strict=False)
        source_has_ovr = any(name.startswith("ovr_classifier.") for name in source)
        if not source_has_ovr:
            model.ovr_classifier.load_state_dict(model.classifier.state_dict(), strict=True)
        print(
            f"warm_start={args.init_artifact} loaded={len(compatible)} "
            f"new_parameters={len(result.missing_keys)} skipped={len(source)-len(compatible)} "
            f"ovr_initialized_from_global={not source_has_ovr}"
        )
    return model, tokenizer, feature_config


def train_model(
    model: MacroF1ActionClassifier,
    tokenizer: Any,
    feature_config: dict[str, Any],
    train_loader: DataLoader,
    valid_loader: DataLoader | None,
    train_labels: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
) -> None:
    model.to(device)
    try:
        model.encoder.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    except TypeError:
        model.encoder.gradient_checkpointing_enable()
    if hasattr(model.encoder.config, "use_cache"):
        model.encoder.config.use_cache = False

    encoder_parameters = list(model.encoder.parameters())
    encoder_ids = {id(parameter) for parameter in encoder_parameters}
    head_parameters = [parameter for parameter in model.parameters() if id(parameter) not in encoder_ids]
    optimizer = torch.optim.AdamW(
        [
            {"params": encoder_parameters, "lr": args.encoder_lr},
            {"params": head_parameters, "lr": args.head_lr},
        ],
        weight_decay=args.weight_decay,
    )
    updates_per_epoch = math.ceil(len(train_loader) / args.grad_accumulation)
    total_updates = max(1, updates_per_epoch * args.epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        int(total_updates * args.warmup_ratio),
        total_updates,
    )
    use_amp, amp_dtype = amp_settings(device, args.precision)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)
    weights = class_weights(train_labels, args.class_weight, args.effective_beta)
    positives = positive_weights(train_labels, args.ovr_positive_weight_cap)
    if weights is not None:
        weights = weights.to(device)
        print(f"class_weights={weights.detach().cpu().numpy().round(3).tolist()}")
    positives = positives.to(device)
    print(f"ovr_positive_weights={positives.detach().cpu().numpy().round(3).tolist()}")
    inherited_bias = load_calibration_bias(args.calibration_artifact)

    best_macro = -1.0
    optimizer.zero_grad(set_to_none=True)
    names = ("action", "global", "ovr", "prototype", "group")
    for epoch in range(1, args.epochs + 1):
        model.train()
        cumulative = 0.0
        window_total = 0.0
        window_parts = {name: 0.0 for name in names}
        window_count = 0
        for step, batch in enumerate(train_loader, start=1):
            batch = batch_to_device(batch, device)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                output = model(**model_inputs(batch))
                loss, parts = compute_loss(output, batch["labels"], weights, positives, args)
                scaled = loss / args.grad_accumulation
            scaler.scale(scaled).backward()
            value = float(loss.detach().cpu())
            cumulative += value
            window_total += value
            window_count += 1
            for name, part in parts.items():
                window_parts[name] += float(part.detach().cpu())

            if step % args.grad_accumulation == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                scale_before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if (not scaler.is_enabled()) or scaler.get_scale() >= scale_before:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if step % args.log_steps == 0 or step == len(train_loader):
                part_text = " ".join(
                    f"{name}={window_parts[name]/window_count:.4f}" for name in names
                )
                print(
                    f"epoch={epoch}/{args.epochs} step={step}/{len(train_loader)} "
                    f"window_loss={window_total/window_count:.5f} cumulative_loss={cumulative/step:.5f} "
                    f"{part_text} ovr_gate={torch.sigmoid(model.ovr_gate_logits).mean().item():.4f} "
                    f"prototype_gate={torch.sigmoid(model.prototype_gate_logits).mean().item():.4f} "
                    f"lr={scheduler.get_last_lr()[0]:.3e}"
                )
                window_total = 0.0
                window_count = 0
                for name in names:
                    window_parts[name] = 0.0

        if valid_loader is not None:
            logits, labels = collect_logits(model, valid_loader, device, use_amp, amp_dtype)
            raw_predictions = logits.argmax(axis=1)
            raw_macro = float(f1_score(labels, raw_predictions, average="macro"))
            bias, calibrated_macro = optimize_class_bias(
                logits,
                labels,
                args.calibration_rounds,
                args.calibration_max_abs,
                args.calibration_step,
            )
            predictions = (logits + bias[None, :]).argmax(axis=1)
            accuracy = float(accuracy_score(labels, predictions))
            print(
                f"epoch={epoch} raw_macro_f1={raw_macro:.6f} "
                f"calibrated_macro_f1={calibrated_macro:.6f} accuracy={accuracy:.6f}"
            )
            print(
                classification_report(
                    labels,
                    predictions,
                    labels=list(range(len(ACTIONS))),
                    target_names=list(ACTIONS),
                    digits=4,
                    zero_division=0,
                )
            )
            print("confusion_matrix=" + json.dumps(confusion_matrix(labels, predictions).tolist()))
            if calibrated_macro > best_macro:
                best_macro = calibrated_macro
                save_artifact(model, tokenizer, feature_config, args.output_dir, args, bias)
        elif epoch == args.epochs:
            save_artifact(model, tokenizer, feature_config, args.output_dir, args, inherited_bias)


@torch.no_grad()
def predict_probabilities(
    samples: list[dict[str, Any]], model_dir: Path, batch_size: int
) -> np.ndarray:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, config = load_artifact(model_dir, device)
    feature_config = config["feature_config"]
    loader = DataLoader(
        ActionDataset(samples, None, feature_config),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
        collate_fn=make_collate(tokenizer, int(config["max_length"])),
    )
    bias = torch.tensor(config.get("class_bias", [0.0] * len(ACTIONS)), device=device)
    rows: list[np.ndarray] = []
    use_amp = device.type == "cuda"
    for batch in loader:
        batch = batch_to_device(batch, device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            output = model(**model_inputs(batch))
        logits = output["logits"].float() + bias.float()
        rows.append(torch.softmax(logits, dim=-1).cpu().numpy())
    return np.concatenate(rows, axis=0)


def write_submission(model_dir: Path, data_dir: Path, output_path: Path, batch_size: int) -> None:
    samples = load_jsonl(data_dir / "test.jsonl")
    ids = [str(sample.get("id", "")) for sample in samples]
    probabilities = predict_probabilities(samples, model_dir, batch_size)
    predictions = [ACTIONS[index] for index in probabilities.argmax(axis=1)]
    prediction_map = dict(zip(ids, predictions, strict=True))
    with (data_dir / "sample_submission.csv").open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    sample_ids = [row["id"] for row in rows]
    if len(ids) != len(set(ids)) or set(ids) != set(sample_ids):
        raise ValueError("test.jsonl and sample_submission.csv ids do not match")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["id", "action"])
        writer.writeheader()
        for sample_id in sample_ids:
            writer.writerow({"id": sample_id, "action": prediction_map[sample_id]})
    print(f"submission_saved={output_path} rows={len(sample_ids):,}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("./data"))
    parser.add_argument("--mode", choices=("validate", "train-full", "predict"), default="train-full")
    parser.add_argument("--model-name", default="microsoft/mdeberta-v3-base")
    parser.add_argument("--output-dir", type=Path, default=Path("./artifacts/mdeberta_10_macro_f1"))
    parser.add_argument("--submission-out", type=Path, default=Path("./output/mdeberta_10.csv"))
    parser.add_argument("--init-artifact", type=Path, default=None)
    parser.add_argument("--calibration-artifact", type=Path, default=None)
    parser.add_argument("--experiment-name", default="10_single_encoder_macro_f1")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--grad-accumulation", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--recent-events", type=int, default=6)
    parser.add_argument("--max-actions", type=int, default=6)
    parser.add_argument("--encoder-lr", type=float, default=8e-6)
    parser.add_argument("--head-lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--label-smoothing", type=float, default=0.03)
    parser.add_argument(
        "--class-weight",
        choices=("none", "balanced", "sqrt_balanced", "effective_number"),
        default="sqrt_balanced",
    )
    parser.add_argument("--effective-beta", type=float, default=0.9999)
    parser.add_argument("--focal-gamma", type=float, default=1.5)
    parser.add_argument("--global-aux-weight", type=float, default=0.2)
    parser.add_argument("--ovr-loss-weight", type=float, default=0.5)
    parser.add_argument("--prototype-loss-weight", type=float, default=0.1)
    parser.add_argument("--group-loss-weight", type=float, default=0.15)
    parser.add_argument("--ovr-positive-weight-cap", type=float, default=5.0)
    parser.add_argument("--asl-gamma-positive", type=float, default=1.0)
    parser.add_argument("--asl-gamma-negative", type=float, default=4.0)
    parser.add_argument("--asl-clip", type=float, default=0.05)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--precision", choices=("auto", "fp32", "fp16", "bf16"), default="fp16")
    parser.add_argument("--valid-size", type=float, default=0.2)
    parser.add_argument("--calibration-rounds", type=int, default=2)
    parser.add_argument("--calibration-max-abs", type=float, default=0.6)
    parser.add_argument("--calibration-step", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-steps", type=int, default=100)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    if args.mode == "predict":
        write_submission(args.output_dir, args.data_dir, args.submission_out, args.eval_batch_size)
        return
    if not torch.cuda.is_available():
        raise RuntimeError("Experiment-10 training requires a CUDA GPU")

    samples = load_jsonl(args.data_dir / "train.jsonl", limit=args.limit)
    label_map = load_labels(args.data_dir / "train_labels.csv")
    ids = [str(sample.get("id", "")) for sample in samples]
    labels = np.asarray([ACTION_TO_LABEL[label_map[sample_id]] for sample_id in ids], dtype=np.int64)
    groups = np.asarray([session_id(sample_id) for sample_id in ids])
    if args.mode == "validate":
        splitter = GroupShuffleSplit(n_splits=1, test_size=args.valid_size, random_state=args.seed)
        train_index, valid_index = next(splitter.split(samples, labels, groups=groups))
        train_samples = [samples[index] for index in train_index]
        valid_samples = [samples[index] for index in valid_index]
        train_labels = labels[train_index]
        valid_labels = labels[valid_index]
    else:
        train_samples = samples
        valid_samples = []
        train_labels = labels
        valid_labels = np.asarray([], dtype=np.int64)

    model, tokenizer, feature_config = build_model_and_tokenizer(args, train_samples)
    collate = make_collate(tokenizer, args.max_length)
    print(
        f"mode={args.mode} train_rows={len(train_samples):,} valid_rows={len(valid_samples):,} "
        f"max_length={args.max_length} recent_events={args.recent_events}"
    )
    train_loader = DataLoader(
        ActionDataset(train_samples, train_labels, feature_config),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate,
    )
    valid_loader = None
    if valid_samples:
        valid_loader = DataLoader(
            ActionDataset(valid_samples, valid_labels, feature_config),
            batch_size=args.eval_batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
            collate_fn=collate,
        )
    train_model(
        model,
        tokenizer,
        feature_config,
        train_loader,
        valid_loader,
        train_labels,
        args,
        torch.device("cuda"),
    )


if __name__ == "__main__":
    main()
