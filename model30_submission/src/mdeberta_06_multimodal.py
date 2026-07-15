"""Experiment 06: offline mDeBERTa-v3-base multimodal action classifier.

Text and recent history are encoded by mDeBERTa. Session/workspace metadata is
processed by categorical embeddings and a numeric MLP. The recent action
sequence is processed by a small Transformer encoder. All branches are fused
for 14-class classification.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import GroupShuffleSplit
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoConfig,
    AutoModel,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)


ACTIONS = (
    "read_file",
    "grep_search",
    "list_directory",
    "glob_pattern",
    "edit_file",
    "write_file",
    "apply_patch",
    "run_bash",
    "run_tests",
    "lint_or_typecheck",
    "ask_user",
    "plan_task",
    "web_search",
    "respond_only",
)
ACTION_TO_LABEL = {action: index for index, action in enumerate(ACTIONS)}
ACTION_TO_ID = {action: index + 1 for index, action in enumerate(ACTIONS)}

ACTION_GROUPS = (
    "inspect",
    "modify",
    "execute",
    "decide",
)
ACTION_TO_GROUP = {
    "read_file": 0,
    "grep_search": 0,
    "list_directory": 0,
    "glob_pattern": 0,
    "edit_file": 1,
    "write_file": 1,
    "apply_patch": 1,
    "run_bash": 2,
    "run_tests": 2,
    "lint_or_typecheck": 2,
    "ask_user": 3,
    "plan_task": 3,
    "web_search": 3,
    "respond_only": 3,
}
LABEL_TO_GROUP = torch.tensor(
    [ACTION_TO_GROUP[action] for action in ACTIONS], dtype=torch.long
)

USER_TIER = {"enterprise": 1, "pro": 2, "free": 3}
LANGUAGE_PREF = {"ko": 1, "en": 2, "mixed": 3}
CI_STATUS = {"passed": 1, "failed": 2, "none": 3}

SPECIAL_TOKENS = (
    "[CURRENT]",
    "[HIST_USER]",
    "[HIST_ACTION]",
    "[HIST_ARGS]",
    "[HIST_RESULT]",
)


def safe_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def safe_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def load_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as file:
        for line_no, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: JSONL row must be an object")
            rows.append(row)
            if limit is not None and len(rows) >= limit:
                break
    return rows


def load_labels(path: Path) -> dict[str, str]:
    labels: dict[str, str] = {}
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != ["id", "action"]:
            raise ValueError(f"Unexpected label columns: {reader.fieldnames}")
        for row in reader:
            if row["id"] in labels:
                raise ValueError(f"Duplicate label id: {row['id']}")
            if row["action"] not in ACTION_TO_LABEL:
                raise ValueError(f"Unknown action: {row['action']}")
            labels[row["id"]] = row["action"]
    return labels


def session_id(sample_id: str) -> str:
    return sample_id.rsplit("-step_", maxsplit=1)[0]


def current_prompt(sample: dict[str, Any]) -> str:
    value = sample.get("current_prompt", "")
    return value if isinstance(value, str) else str(value or "")


def serialize_text(
    sample: dict[str, Any],
    recent_events: int,
    history_recency_markers: bool = False,
) -> str:
    """Keep the current prompt first, then history ordered by recency.

    Recency markers intentionally use ordinary tokenizer pieces instead of new
    special tokens. This keeps the input embedding shape compatible with older
    offline artifacts when an experiment is warm-started.
    """
    parts = ["[CURRENT]", current_prompt(sample)]
    history = safe_list(sample.get("history"))[-recent_events:]
    for recency, event in enumerate(reversed(history)):
        if not isinstance(event, dict):
            continue
        if history_recency_markers:
            parts.append(f"HISTORY_RECENCY={recency}")
        if event.get("role") == "user":
            parts.extend(("[HIST_USER]", str(event.get("content", ""))[:800]))
        elif event.get("role") == "assistant_action":
            parts.extend(
                (
                    "[HIST_ACTION]",
                    str(event.get("name", "unknown")),
                    "[HIST_ARGS]",
                    json.dumps(
                        event.get("args", {}), ensure_ascii=False, sort_keys=True
                    )[:400],
                    "[HIST_RESULT]",
                    str(event.get("result_summary", ""))[:500],
                )
            )
    return "\n".join(parts)


def previous_actions(sample: dict[str, Any]) -> list[str]:
    return [
        str(event.get("name", ""))
        for event in safe_list(sample.get("history"))
        if isinstance(event, dict) and event.get("role") == "assistant_action"
    ]


def primary_language(sample: dict[str, Any]) -> str:
    meta = safe_dict(sample.get("session_meta"))
    workspace = safe_dict(meta.get("workspace"))
    mix = safe_dict(workspace.get("language_mix"))
    numeric = {
        str(key): float(value)
        for key, value in mix.items()
        if isinstance(value, (int, float))
    }
    return max(numeric, key=numeric.get) if numeric else "<none>"


def collect_code_languages(samples: Iterable[dict[str, Any]]) -> list[str]:
    counts: Counter[str] = Counter()
    for sample in samples:
        meta = safe_dict(sample.get("session_meta"))
        workspace = safe_dict(meta.get("workspace"))
        for language in safe_dict(workspace.get("language_mix")):
            counts[str(language)] += 1
    return [language for language, _ in counts.most_common()]


def raw_features(
    sample: dict[str, Any], code_languages: list[str], max_actions: int
) -> tuple[list[int], np.ndarray, np.ndarray]:
    meta = safe_dict(sample.get("session_meta"))
    workspace = safe_dict(meta.get("workspace"))
    history = safe_list(sample.get("history"))
    actions = previous_actions(sample)
    language_mix = safe_dict(workspace.get("language_mix"))
    language_to_id = {language: index + 1 for index, language in enumerate(code_languages)}

    git_dirty = workspace.get("git_dirty")
    git_dirty_id = 0 if not isinstance(git_dirty, bool) else (2 if git_dirty else 1)
    categorical = [
        USER_TIER.get(str(meta.get("user_tier", "")), 0),
        LANGUAGE_PREF.get(str(meta.get("language_pref", "")), 0),
        CI_STATUS.get(str(workspace.get("last_ci_status", "")), 0),
        git_dirty_id,
        language_to_id.get(primary_language(sample), 0),
        ACTION_TO_ID.get(actions[-1], 0) if actions else 0,
        ACTION_TO_ID.get(actions[-2], 0) if len(actions) >= 2 else 0,
    ]

    action_counts = Counter(actions)
    numeric = [
        float(meta.get("turn_index", 0) or 0),
        math.log1p(max(0.0, float(meta.get("budget_tokens_remaining", 0) or 0))),
        math.log1p(max(0.0, float(meta.get("elapsed_session_sec", 0) or 0))),
        math.log1p(max(0.0, float(workspace.get("loc", 0) or 0))),
        float(len(safe_list(workspace.get("open_files")))),
        float(len(history)),
        float(len(current_prompt(sample))),
    ]
    numeric.extend(float(action_counts[action]) for action in ACTIONS)
    numeric.extend(float(language_mix.get(language, 0.0) or 0.0) for language in code_languages)

    action_sequence = np.zeros(max_actions, dtype=np.int64)
    recent_actions = actions[-max_actions:]
    for index, action in enumerate(recent_actions):
        action_sequence[index] = ACTION_TO_ID.get(action, 0)
    return categorical, np.asarray(numeric, dtype=np.float32), action_sequence


def build_feature_config(
    samples: list[dict[str, Any]],
    recent_events: int,
    max_actions: int,
    history_recency_markers: bool = False,
) -> dict[str, Any]:
    code_languages = collect_code_languages(samples)
    numeric_rows = [
        raw_features(sample, code_languages, max_actions)[1] for sample in samples
    ]
    numeric_matrix = np.stack(numeric_rows)
    mean = numeric_matrix.mean(axis=0)
    std = numeric_matrix.std(axis=0)
    std[std < 1e-6] = 1.0
    return {
        "code_languages": code_languages,
        "numeric_mean": mean.tolist(),
        "numeric_std": std.tolist(),
        "recent_events": recent_events,
        "history_recency_markers": history_recency_markers,
        "max_actions": max_actions,
        "categorical_sizes": [
            len(USER_TIER) + 1,
            len(LANGUAGE_PREF) + 1,
            len(CI_STATUS) + 1,
            3,
            len(code_languages) + 1,
            len(ACTIONS) + 1,
            len(ACTIONS) + 1,
        ],
        "categorical_dims": [8, 8, 8, 4, 16, 16, 16],
    }


class ActionDataset(Dataset):
    def __init__(
        self,
        samples: list[dict[str, Any]],
        labels: np.ndarray | None,
        feature_config: dict[str, Any],
    ) -> None:
        self.samples = samples
        self.labels = labels
        self.config = feature_config
        self.mean = np.asarray(feature_config["numeric_mean"], dtype=np.float32)
        self.std = np.asarray(feature_config["numeric_std"], dtype=np.float32)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.samples[index]
        categorical, numeric, action_sequence = raw_features(
            sample,
            self.config["code_languages"],
            self.config["max_actions"],
        )
        item: dict[str, Any] = {
            "text": serialize_text(
                sample,
                self.config["recent_events"],
                bool(self.config.get("history_recency_markers", False)),
            ),
            "categorical": categorical,
            "numeric": (numeric - self.mean) / self.std,
            "action_sequence": action_sequence,
            "id": str(sample.get("id", "")),
        }
        if self.labels is not None:
            item["label"] = int(self.labels[index])
        return item


def make_collate(tokenizer: Any, max_length: int):
    def collate(items: list[dict[str, Any]]) -> dict[str, Any]:
        encoded = tokenizer(
            [item["text"] for item in items],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        batch: dict[str, Any] = {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "categorical": torch.tensor(
                [item["categorical"] for item in items], dtype=torch.long
            ),
            "numeric": torch.tensor(
                np.stack([item["numeric"] for item in items]), dtype=torch.float32
            ),
            "action_sequence": torch.tensor(
                np.stack([item["action_sequence"] for item in items]),
                dtype=torch.long,
            ),
            "ids": [item["id"] for item in items],
        }
        if "token_type_ids" in encoded:
            batch["token_type_ids"] = encoded["token_type_ids"]
        if "label" in items[0]:
            batch["labels"] = torch.tensor(
                [item["label"] for item in items], dtype=torch.long
            )
        return batch

    return collate


class MultimodalActionClassifier(nn.Module):
    def __init__(
        self,
        encoder: nn.Module,
        categorical_sizes: list[int],
        categorical_dims: list[int],
        num_numeric: int,
        max_actions: int,
        dropout: float = 0.2,
        use_group_head: bool = False,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        hidden_size = int(encoder.config.hidden_size)
        self.categorical_embeddings = nn.ModuleList(
            nn.Embedding(size, dim) for size, dim in zip(categorical_sizes, categorical_dims)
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
        self.classifier = nn.Sequential(
            nn.LayerNorm(fusion_dim),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, len(ACTIONS)),
        )
        self.group_classifier = (
            nn.Sequential(
                nn.LayerNorm(fusion_dim),
                nn.Dropout(dropout),
                nn.Linear(fusion_dim, 128),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(128, len(ACTION_GROUPS)),
            )
            if use_group_head
            else None
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        categorical: torch.Tensor,
        numeric: torch.Tensor,
        action_sequence: torch.Tensor,
        token_type_ids: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        encoder_kwargs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if token_type_ids is not None:
            encoder_kwargs["token_type_ids"] = token_type_ids
        encoded = self.encoder(**encoder_kwargs).last_hidden_state[:, 0]
        categorical_vector = torch.cat(
            [embedding(categorical[:, i]) for i, embedding in enumerate(self.categorical_embeddings)],
            dim=-1,
        )
        numeric_vector = self.numeric_mlp(numeric)

        positions = torch.arange(
            action_sequence.shape[1], device=action_sequence.device
        ).unsqueeze(0)
        action_vector = self.action_embedding(action_sequence) + self.action_position(positions)
        original_padding_mask = action_sequence.eq(0)
        safe_padding_mask = original_padding_mask.clone()
        all_padding = safe_padding_mask.all(dim=1)
        safe_padding_mask[all_padding, 0] = False
        action_vector = self.action_encoder(
            action_vector, src_key_padding_mask=safe_padding_mask
        )
        valid = (~original_padding_mask).unsqueeze(-1).to(action_vector.dtype)
        action_vector = (action_vector * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)

        fusion = torch.cat(
            (encoded, categorical_vector, numeric_vector, action_vector), dim=-1
        )
        action_logits = self.classifier(fusion)
        if self.group_classifier is None:
            return action_logits
        return action_logits, self.group_classifier(fusion)


def unpack_model_output(
    output: torch.Tensor | tuple[torch.Tensor, torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if isinstance(output, tuple):
        return output
    return output, None


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


def model_inputs(batch: dict[str, Any]) -> dict[str, torch.Tensor]:
    keys = (
        "input_ids",
        "attention_mask",
        "categorical",
        "numeric",
        "action_sequence",
        "token_type_ids",
    )
    return {key: batch[key] for key in keys if key in batch}


def amp_settings(device: torch.device, precision: str) -> tuple[bool, torch.dtype]:
    if device.type != "cuda" or precision == "fp32":
        return False, torch.float32
    if precision == "bf16" or (
        precision == "auto" and torch.cuda.is_bf16_supported()
    ):
        return True, torch.bfloat16
    return True, torch.float16


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    model.eval()
    predictions: list[int] = []
    labels: list[int] = []
    for batch in loader:
        batch = batch_to_device(batch, device)
        with torch.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=use_amp
        ):
            logits, _ = unpack_model_output(model(**model_inputs(batch)))
        predictions.extend(logits.argmax(dim=-1).cpu().tolist())
        labels.extend(batch["labels"].cpu().tolist())
    y_true = np.asarray(labels)
    y_pred = np.asarray(predictions)
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
    }
    return metrics, y_true, y_pred


def class_weights(labels: np.ndarray, mode: str) -> torch.Tensor | None:
    if mode == "none":
        return None
    counts = np.bincount(labels, minlength=len(ACTIONS)).astype(np.float32)
    weights = np.zeros_like(counts)
    present = counts > 0
    if mode == "balanced":
        weights[present] = len(labels) / (len(ACTIONS) * counts[present])
    elif mode == "sqrt_balanced":
        weights[present] = 1.0 / np.sqrt(counts[present])
        weights[present] /= weights[present].mean()
    else:
        raise ValueError(f"Unknown class-weight mode: {mode}")
    return torch.tensor(weights, dtype=torch.float32)


def focal_cross_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    weights: torch.Tensor | None,
    gamma: float,
    label_smoothing: float,
) -> torch.Tensor:
    if gamma <= 0:
        return nn.functional.cross_entropy(
            logits,
            labels,
            weight=weights,
            label_smoothing=label_smoothing,
        )
    per_sample = nn.functional.cross_entropy(
        logits,
        labels,
        label_smoothing=label_smoothing,
        reduction="none",
    )
    true_probability = torch.softmax(logits, dim=-1).gather(
        1, labels.unsqueeze(1)
    ).squeeze(1)
    loss = per_sample * (1.0 - true_probability).pow(gamma)
    if weights is not None:
        sample_weights = weights[labels]
        return (loss * sample_weights).sum() / sample_weights.sum().clamp_min(1e-8)
    return loss.mean()


def encoder_layers(encoder: nn.Module) -> list[nn.Module]:
    backbone = getattr(encoder, "encoder", None)
    layers = getattr(backbone, "layer", None)
    if layers is None:
        raise ValueError(
            f"Cannot locate Transformer layers on encoder type {type(encoder).__name__}"
        )
    return list(layers)


def configure_partial_encoder_training(
    encoder: nn.Module, train_last_layers: int
) -> tuple[int, int]:
    layers = encoder_layers(encoder)
    if train_last_layers < 0 or train_last_layers > len(layers):
        raise ValueError(
            f"--train-last-encoder-layers must be between 0 and {len(layers)}"
        )
    if train_last_layers == 0:
        for parameter in encoder.parameters():
            parameter.requires_grad_(True)
    else:
        for parameter in encoder.parameters():
            parameter.requires_grad_(False)
        for layer in layers[-train_last_layers:]:
            for parameter in layer.parameters():
                parameter.requires_grad_(True)
    trainable = sum(parameter.numel() for parameter in encoder.parameters() if parameter.requires_grad)
    total = sum(parameter.numel() for parameter in encoder.parameters())
    print(
        f"encoder_layers_total={len(layers)} encoder_layers_trainable="
        f"{len(layers) if train_last_layers == 0 else train_last_layers} "
        f"encoder_parameters_trainable={trainable:,}/{total:,}"
    )
    return len(layers), trainable


def set_frozen_encoder_eval(encoder: nn.Module, train_last_layers: int) -> None:
    if train_last_layers <= 0:
        return
    embeddings = getattr(encoder, "embeddings", None)
    if embeddings is not None:
        embeddings.eval()
    layers = encoder_layers(encoder)
    for layer in layers[:-train_last_layers]:
        layer.eval()


def save_artifact(
    model: MultimodalActionClassifier,
    tokenizer: Any,
    feature_config: dict[str, Any],
    output_dir: Path,
    max_length: int,
    dropout: float,
    experiment_name: str,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(output_dir / "tokenizer")
    model.encoder.config.save_pretrained(output_dir / "encoder_config")
    config = {
        "experiment": experiment_name,
        "actions": ACTIONS,
        "feature_config": feature_config,
        "max_length": max_length,
        "dropout": dropout,
        "use_group_head": model.group_classifier is not None,
        "state_dtype": "float16",
    }
    (output_dir / "multimodal_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    state: dict[str, torch.Tensor] = {}
    for name, tensor in model.state_dict().items():
        value = tensor.detach().cpu()
        if value.is_floating_point():
            value = value.to(torch.float16)
        state[name] = value.contiguous()
    save_file(state, output_dir / "model.safetensors")
    print(f"artifact_saved={output_dir}")


def load_artifact(
    model_dir: Path, device: torch.device
) -> tuple[MultimodalActionClassifier, Any, dict[str, Any]]:
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    artifact_config = json.loads(
        (model_dir / "multimodal_config.json").read_text(encoding="utf-8")
    )
    feature_config = artifact_config["feature_config"]
    tokenizer = AutoTokenizer.from_pretrained(
        model_dir / "tokenizer", local_files_only=True, use_fast=True
    )
    encoder_config = AutoConfig.from_pretrained(
        model_dir / "encoder_config", local_files_only=True
    )
    encoder = AutoModel.from_config(encoder_config, trust_remote_code=False)
    model = MultimodalActionClassifier(
        encoder=encoder,
        categorical_sizes=feature_config["categorical_sizes"],
        categorical_dims=feature_config["categorical_dims"],
        num_numeric=len(feature_config["numeric_mean"]),
        max_actions=feature_config["max_actions"],
        dropout=float(artifact_config["dropout"]),
        use_group_head=bool(artifact_config.get("use_group_head", False)),
    )
    int8_path = model_dir / "model_int8.safetensors"
    if int8_path.is_file():
        # Compact submission artifacts use per-row INT8 only for transport.
        # Dequantization happens before loading, so inference still uses the
        # model's normal float16 CUDA execution path.
        from weight_archive_int8 import load_int8_state

        print(f"loading_compact_int8_checkpoint={int8_path}")
        state = load_int8_state(int8_path, dtype=torch.float16)
    else:
        state = load_file(model_dir / "model.safetensors", device="cpu")
    model.load_state_dict(state, strict=True)
    if device.type == "cuda":
        model = model.to(device=device, dtype=torch.float16)
    else:
        model = model.to(device=device, dtype=torch.float32)
    model.eval()
    return model, tokenizer, artifact_config


def train_model(
    model: MultimodalActionClassifier,
    train_loader: DataLoader,
    valid_loader: DataLoader | None,
    train_labels: np.ndarray,
    tokenizer: Any,
    feature_config: dict[str, Any],
    args: argparse.Namespace,
    device: torch.device,
) -> None:
    model.to(device)
    configure_partial_encoder_training(model.encoder, args.train_last_encoder_layers)
    if args.train_last_encoder_layers == 0:
        try:
            model.encoder.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        except TypeError:
            model.encoder.gradient_checkpointing_enable()
    else:
        try:
            model.encoder.gradient_checkpointing_disable()
        except AttributeError:
            pass
        print("gradient_checkpointing=disabled_for_partial_encoder_training")
    if hasattr(model.encoder.config, "use_cache"):
        model.encoder.config.use_cache = False

    all_encoder_parameters = list(model.encoder.parameters())
    encoder_ids = {id(parameter) for parameter in all_encoder_parameters}
    encoder_parameters = [
        parameter for parameter in all_encoder_parameters if parameter.requires_grad
    ]
    head_parameters = [
        parameter
        for parameter in model.parameters()
        if id(parameter) not in encoder_ids and parameter.requires_grad
    ]
    trainable_parameters = encoder_parameters + head_parameters
    print(
        f"head_parameters_trainable={sum(parameter.numel() for parameter in head_parameters):,} "
        f"all_parameters_trainable={sum(parameter.numel() for parameter in trainable_parameters):,}"
    )
    optimizer = torch.optim.AdamW(
        [
            {"params": encoder_parameters, "lr": args.encoder_lr},
            {"params": head_parameters, "lr": args.head_lr},
        ],
        weight_decay=args.weight_decay,
    )
    updates_per_epoch = math.ceil(len(train_loader) / args.grad_accumulation)
    total_updates = updates_per_epoch * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_updates * args.warmup_ratio),
        num_training_steps=total_updates,
    )
    use_amp, amp_dtype = amp_settings(device, args.precision)
    scaler = torch.amp.GradScaler(
        "cuda", enabled=use_amp and amp_dtype == torch.float16
    )
    weights = class_weights(train_labels, args.class_weight)
    if weights is not None:
        weights = weights.to(device)

    best_macro_f1 = -1.0
    optimizer.zero_grad(set_to_none=True)
    training_started = time.monotonic()
    total_micro_steps = len(train_loader) * args.epochs
    for epoch in range(1, args.epochs + 1):
        model.train()
        set_frozen_encoder_eval(model.encoder, args.train_last_encoder_layers)
        running_loss = 0.0
        for step, batch in enumerate(train_loader, start=1):
            batch = batch_to_device(batch, device)
            with torch.autocast(
                device_type=device.type, dtype=amp_dtype, enabled=use_amp
            ):
                logits, group_logits = unpack_model_output(model(**model_inputs(batch)))
                action_loss = focal_cross_entropy(
                    logits,
                    batch["labels"],
                    weights,
                    args.focal_gamma,
                    args.label_smoothing,
                )
                loss = action_loss
                if group_logits is not None and args.aux_group_weight > 0:
                    group_labels = LABEL_TO_GROUP.to(device)[batch["labels"]]
                    group_loss = nn.functional.cross_entropy(
                        group_logits, group_labels, label_smoothing=args.label_smoothing
                    )
                    loss = action_loss + args.aux_group_weight * group_loss
                scaled_loss = loss / args.grad_accumulation
            scaler.scale(scaled_loss).backward()
            running_loss += float(loss.detach().cpu())

            if step % args.grad_accumulation == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(trainable_parameters, args.max_grad_norm)
                scale_before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                optimizer_ran = (not scaler.is_enabled()) or (
                    scaler.get_scale() >= scale_before
                )
                if optimizer_ran:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if step % args.log_steps == 0 or step == len(train_loader):
                completed_steps = (epoch - 1) * len(train_loader) + step
                elapsed = time.monotonic() - training_started
                remaining = elapsed / completed_steps * (total_micro_steps - completed_steps)
                print(
                    f"epoch={epoch}/{args.epochs} step={step}/{len(train_loader)} "
                    f"loss={running_loss / step:.5f} lr={scheduler.get_last_lr()[0]:.3e} "
                    f"elapsed_min={elapsed/60:.1f} eta_min={remaining/60:.1f}"
                )

        if valid_loader is not None:
            metrics, y_true, y_pred = evaluate(
                model, valid_loader, device, use_amp, amp_dtype
            )
            print(
                f"epoch={epoch} valid_accuracy={metrics['accuracy']:.6f} "
                f"valid_macro_f1={metrics['macro_f1']:.6f}"
            )
            print(
                classification_report(
                    y_true,
                    y_pred,
                    labels=list(range(len(ACTIONS))),
                    target_names=list(ACTIONS),
                    digits=4,
                    zero_division=0,
                )
            )
            if metrics["macro_f1"] > best_macro_f1:
                best_macro_f1 = metrics["macro_f1"]
                save_artifact(
                    model,
                    tokenizer,
                    feature_config,
                    args.output_dir,
                    args.max_length,
                    args.dropout,
                    args.experiment_name,
                )
        elif epoch == args.epochs:
            save_artifact(
                model,
                tokenizer,
                feature_config,
                args.output_dir,
                args.max_length,
                args.dropout,
                args.experiment_name,
            )


@torch.no_grad()
def predict_probabilities_with_groups(
    samples: list[dict[str, Any]],
    model_dir: Path,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray | None]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, artifact_config = load_artifact(model_dir, device)
    feature_config = artifact_config["feature_config"]
    dataset = ActionDataset(samples, None, feature_config)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
        collate_fn=make_collate(tokenizer, int(artifact_config["max_length"])),
    )
    probabilities: list[np.ndarray] = []
    group_probabilities: list[np.ndarray] = []
    has_group_head = model.group_classifier is not None
    use_amp = device.type == "cuda"
    for batch in loader:
        batch = batch_to_device(batch, device)
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=use_amp,
        ):
            logits, group_logits = unpack_model_output(model(**model_inputs(batch)))
        probabilities.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
        if group_logits is not None:
            group_probabilities.append(
                torch.softmax(group_logits.float(), dim=-1).cpu().numpy()
            )
    action_result = np.concatenate(probabilities, axis=0)
    group_result = (
        np.concatenate(group_probabilities, axis=0) if has_group_head else None
    )
    return action_result, group_result


def predict_probabilities(
    samples: list[dict[str, Any]],
    model_dir: Path,
    batch_size: int,
) -> np.ndarray:
    probabilities, _ = predict_probabilities_with_groups(
        samples, model_dir, batch_size
    )
    return probabilities


def predict_records(
    samples: list[dict[str, Any]],
    model_dir: Path,
    batch_size: int,
) -> list[str]:
    probabilities = predict_probabilities(samples, model_dir, batch_size)
    return [ACTIONS[index] for index in probabilities.argmax(axis=1)]


def write_submission(
    model_dir: Path,
    data_dir: Path,
    output_path: Path,
    batch_size: int,
) -> None:
    samples = load_jsonl(data_dir / "test.jsonl")
    test_ids = [str(sample.get("id", "")) for sample in samples]
    predictions = predict_records(samples, model_dir, batch_size)
    prediction_map = dict(zip(test_ids, predictions, strict=True))
    with (data_dir / "sample_submission.csv").open(
        newline="", encoding="utf-8-sig"
    ) as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != ["id", "action"]:
            raise ValueError(f"Unexpected submission columns: {reader.fieldnames}")
        sample_rows = list(reader)
    sample_ids = [row["id"] for row in sample_rows]
    if len(test_ids) != len(set(test_ids)) or set(test_ids) != set(sample_ids):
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
    parser.add_argument(
        "--mode", choices=("validate", "train-full", "predict"), default="validate"
    )
    parser.add_argument(
        "--model-name", default="microsoft/mdeberta-v3-base"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("./artifacts/mdeberta_06")
    )
    parser.add_argument(
        "--submission-out",
        type=Path,
        default=Path("./output/mdeberta_06_submission.csv"),
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--grad-accumulation", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--recent-events", type=int, default=6)
    parser.add_argument(
        "--history-recency-markers",
        action="store_true",
        help="Prefix each serialized history event with its distance from now.",
    )
    parser.add_argument("--max-actions", type=int, default=6)
    parser.add_argument("--encoder-lr", type=float, default=2e-5)
    parser.add_argument("--head-lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.06)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument(
        "--class-weight",
        choices=("none", "balanced", "sqrt_balanced"),
        default="balanced",
    )
    parser.add_argument(
        "--focal-gamma",
        type=float,
        default=0.0,
        help="Focal modulation; 0 preserves the original cross-entropy loss.",
    )
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--aux-group-weight", type=float, default=0.0)
    parser.add_argument("--experiment-name", default="06_mdeberta_multimodal")
    parser.add_argument(
        "--init-artifact",
        type=Path,
        default=None,
        help="Warm-start from an offline experiment-06/07 artifact.",
    )
    parser.add_argument(
        "--train-last-encoder-layers",
        type=int,
        default=0,
        help="0 trains the full encoder; N freezes it except for the last N blocks.",
    )
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--precision", choices=("auto", "fp32", "fp16", "bf16"), default="fp16")
    parser.add_argument("--valid-size", type=float, default=0.2)
    parser.add_argument(
        "--validation-ids",
        type=Path,
        default=None,
        help="Optional newline-delimited fixed validation ids. All other rows train.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-steps", type=int, default=100)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    if args.mode == "predict":
        write_submission(
            args.output_dir,
            args.data_dir,
            args.submission_out,
            args.eval_batch_size,
        )
        return
    if not torch.cuda.is_available():
        raise RuntimeError("mDeBERTa training requires a CUDA GPU in this configuration")

    samples = load_jsonl(args.data_dir / "train.jsonl", limit=args.limit)
    label_map = load_labels(args.data_dir / "train_labels.csv")
    ids = [str(sample.get("id", "")) for sample in samples]
    missing = [sample_id for sample_id in ids if sample_id not in label_map]
    if missing:
        raise ValueError(f"Missing labels for {len(missing)} rows; first={missing[0]}")
    labels = np.asarray([ACTION_TO_LABEL[label_map[sample_id]] for sample_id in ids])
    groups = np.asarray([session_id(sample_id) for sample_id in ids])

    if args.mode == "validate":
        if args.validation_ids is not None:
            requested = {
                line.strip()
                for line in args.validation_ids.read_text(encoding="utf-8").splitlines()
                if line.strip()
            }
            unknown = requested - set(ids)
            if unknown:
                raise ValueError(
                    f"Validation manifest contains {len(unknown)} unknown ids; "
                    f"first={next(iter(unknown))}"
                )
            valid_mask = np.asarray([sample_id in requested for sample_id in ids])
            valid_index = np.flatnonzero(valid_mask)
            train_index = np.flatnonzero(~valid_mask)
            if len(valid_index) == 0 or len(train_index) == 0:
                raise ValueError("Fixed validation manifest produced an empty split")
            train_groups = set(groups[train_index])
            valid_groups = set(groups[valid_index])
            overlap = train_groups & valid_groups
            if overlap:
                raise ValueError(
                    f"Fixed validation split leaks {len(overlap)} sessions; "
                    f"first={next(iter(overlap))}"
                )
            print(
                f"fixed_validation_manifest={args.validation_ids} "
                f"train={len(train_index):,} valid={len(valid_index):,}"
            )
        else:
            splitter = GroupShuffleSplit(
                n_splits=1, test_size=args.valid_size, random_state=args.seed
            )
            train_index, valid_index = next(
                splitter.split(samples, labels, groups=groups)
            )
        train_samples = [samples[index] for index in train_index]
        valid_samples = [samples[index] for index in valid_index]
        train_labels = labels[train_index]
        valid_labels = labels[valid_index]
    else:
        train_samples = samples
        valid_samples = []
        train_labels = labels
        valid_labels = np.asarray([], dtype=np.int64)

    if args.init_artifact is not None:
        init_config = json.loads(
            (args.init_artifact / "multimodal_config.json").read_text(encoding="utf-8")
        )
        feature_config = dict(init_config["feature_config"])
        feature_config["recent_events"] = args.recent_events
        feature_config["history_recency_markers"] = args.history_recency_markers
        if int(feature_config["max_actions"]) != args.max_actions:
            raise ValueError(
                "--max-actions must match the warm-start artifact: "
                f"{feature_config['max_actions']}"
            )
        tokenizer = AutoTokenizer.from_pretrained(
            args.init_artifact / "tokenizer", local_files_only=True, use_fast=True
        )
        encoder_config = AutoConfig.from_pretrained(
            args.init_artifact / "encoder_config", local_files_only=True
        )
        encoder = AutoModel.from_config(encoder_config, trust_remote_code=False)
        model = MultimodalActionClassifier(
            encoder=encoder,
            categorical_sizes=feature_config["categorical_sizes"],
            categorical_dims=feature_config["categorical_dims"],
            num_numeric=len(feature_config["numeric_mean"]),
            max_actions=feature_config["max_actions"],
            dropout=args.dropout,
            use_group_head=args.aux_group_weight > 0,
        )
        init_state = load_file(args.init_artifact / "model.safetensors", device="cpu")
        incompatible = model.load_state_dict(init_state, strict=False)
        unexpected = list(incompatible.unexpected_keys)
        missing_non_group = [
            key for key in incompatible.missing_keys if not key.startswith("group_classifier.")
        ]
        if unexpected or missing_non_group:
            raise ValueError(
                f"Incompatible init artifact: missing={missing_non_group}, "
                f"unexpected={unexpected}"
            )
        print(
            f"warm_start={args.init_artifact} "
            f"new_group_parameters={len(incompatible.missing_keys)}"
        )
    else:
        feature_config = build_feature_config(
            train_samples,
            args.recent_events,
            args.max_actions,
            args.history_recency_markers,
        )
        tokenizer = AutoTokenizer.from_pretrained(
            args.model_name, use_fast=True, trust_remote_code=False
        )
        tokenizer.add_special_tokens(
            {"additional_special_tokens": list(SPECIAL_TOKENS)}
        )
        encoder = AutoModel.from_pretrained(
            args.model_name, trust_remote_code=False, dtype=torch.float32
        )
        encoder.resize_token_embeddings(len(tokenizer))
        model = MultimodalActionClassifier(
            encoder=encoder,
            categorical_sizes=feature_config["categorical_sizes"],
            categorical_dims=feature_config["categorical_dims"],
            num_numeric=len(feature_config["numeric_mean"]),
            max_actions=args.max_actions,
            dropout=args.dropout,
            use_group_head=args.aux_group_weight > 0,
        )
    print(
        f"mode={args.mode} train_rows={len(train_samples):,} "
        f"valid_rows={len(valid_samples):,} languages={len(feature_config['code_languages'])}"
    )

    train_dataset = ActionDataset(train_samples, train_labels, feature_config)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=make_collate(tokenizer, args.max_length),
    )
    valid_loader = None
    if valid_samples:
        valid_dataset = ActionDataset(valid_samples, valid_labels, feature_config)
        valid_loader = DataLoader(
            valid_dataset,
            batch_size=args.eval_batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
            collate_fn=make_collate(tokenizer, args.max_length),
        )
    train_model(
        model,
        train_loader,
        valid_loader,
        train_labels,
        tokenizer,
        feature_config,
        args,
        torch.device("cuda"),
    )


if __name__ == "__main__":
    main()
