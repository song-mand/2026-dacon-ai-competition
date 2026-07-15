"""Experiment 09: dual-stream hierarchical transition classifier.

The current prompt and conversation history are encoded separately by one
shared mDeBERTa encoder. History marker states are processed by a temporal
Transformer and attended to by the current-prompt representation. Structured
workspace/action features are fused with the text state. A global action head,
group specialists, and a transition head are combined through learned residual
gates. Training and model selection target session-split macro F1.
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
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from mdeberta_06_multimodal import (
    ACTIONS,
    ACTION_GROUPS,
    ACTION_TO_GROUP,
    ACTION_TO_LABEL,
    LABEL_TO_GROUP,
    SPECIAL_TOKENS,
    amp_settings,
    build_feature_config,
    current_prompt,
    load_jsonl,
    load_labels,
    raw_features,
    safe_list,
    session_id,
    set_seed,
)


GROUP_ACTION_INDICES = tuple(
    tuple(index for index, action in enumerate(ACTIONS) if ACTION_TO_GROUP[action] == group)
    for group in range(len(ACTION_GROUPS))
)
LABEL_TO_LOCAL = torch.tensor(
    [GROUP_ACTION_INDICES[ACTION_TO_GROUP[action]].index(index) for index, action in enumerate(ACTIONS)],
    dtype=torch.long,
)


def serialize_history(sample: dict[str, Any], recent_events: int) -> str:
    """Serialize recent events chronologically while retaining recency text."""
    history = safe_list(sample.get("history"))[-recent_events:]
    if not history:
        return "NO PRIOR HISTORY"
    parts: list[str] = []
    for index, event in enumerate(history):
        if not isinstance(event, dict):
            continue
        recency = len(history) - 1 - index
        parts.append(f"HISTORY_RECENCY={recency}")
        if event.get("role") == "user":
            parts.extend(("[HIST_USER]", str(event.get("content", ""))[:900]))
        elif event.get("role") == "assistant_action":
            parts.extend(
                (
                    "[HIST_ACTION]",
                    str(event.get("name", "unknown")),
                    "[HIST_ARGS]",
                    json.dumps(event.get("args", {}), ensure_ascii=False, sort_keys=True)[:500],
                    "[HIST_RESULT]",
                    str(event.get("result_summary", ""))[:600],
                )
            )
    return "\n".join(parts) if parts else "NO PRIOR HISTORY"


class HierarchicalDataset(Dataset):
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
            "prompt_text": current_prompt(sample),
            "history_text": serialize_history(sample, self.config["recent_events"]),
            "categorical": categorical,
            "numeric": (numeric - self.mean) / self.std,
            "action_sequence": action_sequence,
            "id": str(sample.get("id", "")),
        }
        if self.labels is not None:
            item["label"] = int(self.labels[index])
        return item


def make_collate(
    tokenizer: Any,
    max_prompt_length: int,
    max_history_length: int,
    max_events: int,
):
    user_marker_id = int(tokenizer.convert_tokens_to_ids("[HIST_USER]"))
    action_marker_id = int(tokenizer.convert_tokens_to_ids("[HIST_ACTION]"))
    unknown_id = int(tokenizer.unk_token_id)
    if user_marker_id == unknown_id or action_marker_id == unknown_id:
        raise ValueError("Tokenizer artifact is missing history marker tokens")

    def collate(items: list[dict[str, Any]]) -> dict[str, Any]:
        prompt = tokenizer(
            [item["prompt_text"] for item in items],
            padding=True,
            truncation=True,
            max_length=max_prompt_length,
            return_tensors="pt",
        )
        history = tokenizer(
            [item["history_text"] for item in items],
            padding=True,
            truncation=True,
            max_length=max_history_length,
            return_tensors="pt",
        )
        event_positions = torch.zeros((len(items), max_events), dtype=torch.long)
        event_roles = torch.zeros((len(items), max_events), dtype=torch.long)
        event_mask = torch.zeros((len(items), max_events), dtype=torch.bool)
        for row, token_ids in enumerate(history["input_ids"].tolist()):
            markers: list[tuple[int, int]] = []
            for position, token_id in enumerate(token_ids):
                if token_id == user_marker_id:
                    markers.append((position, 1))
                elif token_id == action_marker_id:
                    markers.append((position, 2))
            markers = markers[-max_events:]
            for column, (position, role) in enumerate(markers):
                event_positions[row, column] = position
                event_roles[row, column] = role
                event_mask[row, column] = True

        batch: dict[str, Any] = {
            "prompt_input_ids": prompt["input_ids"],
            "prompt_attention_mask": prompt["attention_mask"],
            "history_input_ids": history["input_ids"],
            "history_attention_mask": history["attention_mask"],
            "history_event_positions": event_positions,
            "history_event_roles": event_roles,
            "history_event_mask": event_mask,
            "categorical": torch.tensor(
                [item["categorical"] for item in items], dtype=torch.long
            ),
            "numeric": torch.tensor(
                np.stack([item["numeric"] for item in items]), dtype=torch.float32
            ),
            "action_sequence": torch.tensor(
                np.stack([item["action_sequence"] for item in items]), dtype=torch.long
            ),
            "ids": [item["id"] for item in items],
        }
        if "token_type_ids" in prompt:
            batch["prompt_token_type_ids"] = prompt["token_type_ids"]
        if "token_type_ids" in history:
            batch["history_token_type_ids"] = history["token_type_ids"]
        if "label" in items[0]:
            batch["labels"] = torch.tensor([item["label"] for item in items], dtype=torch.long)
        return batch

    return collate


class HierarchicalTransitionClassifier(nn.Module):
    def __init__(
        self,
        encoder: nn.Module,
        categorical_sizes: list[int],
        categorical_dims: list[int],
        num_numeric: int,
        max_actions: int,
        max_events: int,
        dropout: float = 0.2,
        event_dim: int = 256,
        fusion_dim: int = 384,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        hidden_size = int(encoder.config.hidden_size)
        self.event_dim = event_dim

        self.prompt_projection = nn.Sequential(
            nn.Linear(hidden_size, event_dim), nn.LayerNorm(event_dim), nn.GELU()
        )
        self.event_projection = nn.Linear(hidden_size, event_dim)
        self.event_role_embedding = nn.Embedding(3, event_dim, padding_idx=0)
        self.event_position_embedding = nn.Embedding(max_events, event_dim)
        event_layer = nn.TransformerEncoderLayer(
            d_model=event_dim,
            nhead=4,
            dim_feedforward=event_dim * 4,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.event_encoder = nn.TransformerEncoder(event_layer, num_layers=2)
        self.history_pool = nn.Sequential(
            nn.Linear(event_dim * 2, event_dim), nn.LayerNorm(event_dim), nn.GELU()
        )
        self.cross_attention = nn.MultiheadAttention(
            event_dim, num_heads=4, dropout=0.1, batch_first=True
        )
        self.cross_norm = nn.LayerNorm(event_dim)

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

        categorical_dim = sum(categorical_dims)
        combined_dim = event_dim * 3 + categorical_dim + 64 + 32
        self.fusion = nn.Sequential(
            nn.LayerNorm(combined_dim),
            nn.Dropout(dropout),
            nn.Linear(combined_dim, fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
        )
        self.global_classifier = nn.Sequential(
            nn.Linear(fusion_dim, 256), nn.GELU(), nn.Dropout(dropout), nn.Linear(256, len(ACTIONS))
        )
        self.group_classifier = nn.Sequential(
            nn.Linear(fusion_dim, 128), nn.GELU(), nn.Dropout(dropout), nn.Linear(128, len(ACTION_GROUPS))
        )
        self.specialists = nn.ModuleList(
            nn.Sequential(
                nn.Linear(fusion_dim, 128),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(128, len(indices)),
            )
            for indices in GROUP_ACTION_INDICES
        )
        transition_dim = event_dim + categorical_dim + 64 + 32
        self.transition_classifier = nn.Sequential(
            nn.LayerNorm(transition_dim),
            nn.Linear(transition_dim, 192),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(192, len(ACTIONS)),
        )
        self.residual_gates = nn.Sequential(nn.Linear(fusion_dim, 2), nn.Sigmoid())

    def _encode_text(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor | None,
    ) -> torch.Tensor:
        kwargs: dict[str, torch.Tensor] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids
        return self.encoder(**kwargs).last_hidden_state

    def _action_state(self, action_sequence: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(action_sequence.shape[1], device=action_sequence.device).unsqueeze(0)
        encoded = self.action_embedding(action_sequence) + self.action_position(positions)
        original_padding = action_sequence.eq(0)
        safe_padding = original_padding.clone()
        safe_padding[safe_padding.all(dim=1), 0] = False
        encoded = self.action_encoder(encoded, src_key_padding_mask=safe_padding)
        valid = (~original_padding).unsqueeze(-1).to(encoded.dtype)
        return (encoded * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)

    def forward(
        self,
        prompt_input_ids: torch.Tensor,
        prompt_attention_mask: torch.Tensor,
        history_input_ids: torch.Tensor,
        history_attention_mask: torch.Tensor,
        history_event_positions: torch.Tensor,
        history_event_roles: torch.Tensor,
        history_event_mask: torch.Tensor,
        categorical: torch.Tensor,
        numeric: torch.Tensor,
        action_sequence: torch.Tensor,
        prompt_token_type_ids: torch.Tensor | None = None,
        history_token_type_ids: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        prompt_hidden = self._encode_text(
            prompt_input_ids, prompt_attention_mask, prompt_token_type_ids
        )
        history_hidden = self._encode_text(
            history_input_ids, history_attention_mask, history_token_type_ids
        )
        prompt_state = self.prompt_projection(prompt_hidden[:, 0])

        gather_index = history_event_positions.unsqueeze(-1).expand(-1, -1, history_hidden.shape[-1])
        events = history_hidden.gather(dim=1, index=gather_index)
        event_positions = torch.arange(events.shape[1], device=events.device).unsqueeze(0)
        events = (
            self.event_projection(events)
            + self.event_role_embedding(history_event_roles)
            + self.event_position_embedding(event_positions)
        )
        original_event_padding = ~history_event_mask
        safe_event_padding = original_event_padding.clone()
        no_events = safe_event_padding.all(dim=1)
        safe_event_padding[no_events, 0] = False
        events = self.event_encoder(events, src_key_padding_mask=safe_event_padding)
        valid_events = history_event_mask.unsqueeze(-1).to(events.dtype)
        mean_event = (events * valid_events).sum(dim=1) / valid_events.sum(dim=1).clamp_min(1.0)
        last_indices = (history_event_mask.sum(dim=1) - 1).clamp_min(0)
        last_event = events[torch.arange(events.shape[0], device=events.device), last_indices]
        last_event = last_event * (~no_events).unsqueeze(-1).to(events.dtype)
        history_state = self.history_pool(torch.cat((mean_event, last_event), dim=-1))
        history_state = history_state * (~no_events).unsqueeze(-1).to(events.dtype)

        cross_state, _ = self.cross_attention(
            prompt_state.unsqueeze(1),
            events,
            events,
            key_padding_mask=safe_event_padding,
            need_weights=False,
        )
        cross_state = self.cross_norm(cross_state[:, 0] + prompt_state)
        cross_state = cross_state * (~no_events).unsqueeze(-1).to(cross_state.dtype)

        categorical_state = torch.cat(
            [embedding(categorical[:, index]) for index, embedding in enumerate(self.categorical_embeddings)],
            dim=-1,
        )
        numeric_state = self.numeric_mlp(numeric)
        action_state = self._action_state(action_sequence)
        fused = self.fusion(
            torch.cat(
                (prompt_state, history_state, cross_state, categorical_state, numeric_state, action_state),
                dim=-1,
            )
        )

        global_logits = self.global_classifier(fused)
        group_logits = self.group_classifier(fused)
        specialist_logits = [head(fused) for head in self.specialists]
        group_log_probs = torch.log_softmax(group_logits, dim=-1)
        hierarchical_logits = torch.cat(
            [
                group_log_probs[:, group : group + 1]
                + torch.log_softmax(specialist_logits[group], dim=-1)
                for group in range(len(ACTION_GROUPS))
            ],
            dim=-1,
        )
        hierarchical_logits = hierarchical_logits - hierarchical_logits.mean(dim=-1, keepdim=True)
        transition_logits = self.transition_classifier(
            torch.cat((history_state, categorical_state, numeric_state, action_state), dim=-1)
        )
        transition_logits = transition_logits - transition_logits.mean(dim=-1, keepdim=True)
        gates = self.residual_gates(fused)
        final_logits = (
            global_logits
            + gates[:, 0:1] * hierarchical_logits
            + gates[:, 1:2] * transition_logits
        )
        return {
            "logits": final_logits,
            "global_logits": global_logits,
            "group_logits": group_logits,
            "specialist_logits": specialist_logits,
            "transition_logits": transition_logits,
            "gates": gates,
        }


MODEL_INPUT_KEYS = (
    "prompt_input_ids",
    "prompt_attention_mask",
    "history_input_ids",
    "history_attention_mask",
    "history_event_positions",
    "history_event_roles",
    "history_event_mask",
    "categorical",
    "numeric",
    "action_sequence",
    "prompt_token_type_ids",
    "history_token_type_ids",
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
        weights = 1.0 / counts
    elif mode == "sqrt_balanced":
        weights = 1.0 / np.sqrt(counts)
    elif mode == "effective_number":
        weights = (1.0 - beta) / (1.0 - np.power(beta, counts))
    else:
        raise ValueError(f"Unknown class-weight mode: {mode}")
    weights = weights / weights.mean()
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
    target_probs = target_log_probs.detach().exp()
    loss = (1.0 - target_probs).pow(gamma) * nll
    if weights is None:
        return loss.mean()
    sample_weights = weights[labels]
    return (loss * sample_weights).sum() / sample_weights.sum().clamp_min(1e-8)


def within_group_loss(
    specialist_logits: list[torch.Tensor],
    labels: torch.Tensor,
    label_smoothing: float,
) -> torch.Tensor:
    groups = LABEL_TO_GROUP.to(labels.device)[labels]
    local_labels = LABEL_TO_LOCAL.to(labels.device)[labels]
    total = labels.new_zeros((), dtype=torch.float32)
    count = 0
    for group, logits in enumerate(specialist_logits):
        selected = groups.eq(group)
        if selected.any():
            loss = nn.functional.cross_entropy(
                logits[selected], local_labels[selected], label_smoothing=label_smoothing
            )
            n = int(selected.sum())
            total = total + loss.float() * n
            count += n
    return total / max(count, 1)


def compute_loss(
    output: dict[str, Any],
    labels: torch.Tensor,
    weights: torch.Tensor | None,
    args: argparse.Namespace,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    action = focal_cross_entropy(
        output["logits"], labels, weights, args.focal_gamma, args.label_smoothing
    )
    global_aux = focal_cross_entropy(
        output["global_logits"], labels, weights, args.focal_gamma, args.label_smoothing
    )
    group_labels = LABEL_TO_GROUP.to(labels.device)[labels]
    group = nn.functional.cross_entropy(
        output["group_logits"], group_labels, label_smoothing=args.label_smoothing
    )
    within = within_group_loss(output["specialist_logits"], labels, args.label_smoothing)
    transition = focal_cross_entropy(
        output["transition_logits"], labels, weights, args.focal_gamma, args.label_smoothing
    )
    total = (
        action
        + args.global_aux_weight * global_aux
        + args.group_loss_weight * group
        + args.within_group_weight * within
        + args.transition_weight * transition
    )
    return total, {
        "action": action,
        "global": global_aux,
        "group": group,
        "within": within,
        "transition": transition,
    }


@torch.no_grad()
def collect_logits(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    logits_rows: list[np.ndarray] = []
    label_rows: list[np.ndarray] = []
    gate_rows: list[np.ndarray] = []
    for batch in loader:
        batch = batch_to_device(batch, device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            output = model(**model_inputs(batch))
        logits_rows.append(output["logits"].float().cpu().numpy())
        label_rows.append(batch["labels"].cpu().numpy())
        gate_rows.append(output["gates"].float().cpu().numpy())
    return np.concatenate(logits_rows), np.concatenate(label_rows), np.concatenate(gate_rows)


def macro_f1_from_logits(logits: np.ndarray, labels: np.ndarray, bias: np.ndarray) -> float:
    predictions = (logits + bias[None, :]).argmax(axis=1)
    return float(f1_score(labels, predictions, average="macro"))


def optimize_class_bias(
    logits: np.ndarray,
    labels: np.ndarray,
    rounds: int,
    max_abs: float,
    step: float,
) -> tuple[np.ndarray, float]:
    bias = np.zeros(len(ACTIONS), dtype=np.float32)
    best = macro_f1_from_logits(logits, labels, bias)
    candidates = np.arange(-max_abs, max_abs + step * 0.5, step, dtype=np.float32)
    for _ in range(rounds):
        changed = False
        for action in range(len(ACTIONS)):
            original = float(bias[action])
            action_best = best
            value_best = original
            for value in candidates:
                bias[action] = value
                score = macro_f1_from_logits(logits, labels, bias)
                if score > action_best:
                    action_best = score
                    value_best = float(value)
            bias[action] = value_best
            if value_best != original:
                changed = True
                best = action_best
        if not changed:
            break
    bias -= bias.mean()
    return bias, macro_f1_from_logits(logits, labels, bias)


def save_artifact(
    model: HierarchicalTransitionClassifier,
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
        "action_groups": ACTION_GROUPS,
        "feature_config": feature_config,
        "max_prompt_length": args.max_prompt_length,
        "max_history_length": args.max_history_length,
        "dropout": args.dropout,
        "event_dim": args.event_dim,
        "fusion_dim": args.fusion_dim,
        "class_bias": class_bias.tolist(),
        "class_weight": args.class_weight,
        "focal_gamma": args.focal_gamma,
        "state_dtype": "float16",
    }
    (output_dir / "hierarchical_config.json").write_text(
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
) -> tuple[HierarchicalTransitionClassifier, Any, dict[str, Any]]:
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    config = json.loads((model_dir / "hierarchical_config.json").read_text(encoding="utf-8"))
    feature_config = config["feature_config"]
    tokenizer = AutoTokenizer.from_pretrained(
        model_dir / "tokenizer", local_files_only=True, use_fast=True
    )
    encoder_config = AutoConfig.from_pretrained(
        model_dir / "encoder_config", local_files_only=True
    )
    encoder = AutoModel.from_config(encoder_config, trust_remote_code=False)
    model = HierarchicalTransitionClassifier(
        encoder,
        feature_config["categorical_sizes"],
        feature_config["categorical_dims"],
        len(feature_config["numeric_mean"]),
        feature_config["max_actions"],
        feature_config["recent_events"],
        float(config["dropout"]),
        int(config["event_dim"]),
        int(config["fusion_dim"]),
    )
    model.load_state_dict(load_file(model_dir / "model.safetensors", device="cpu"), strict=True)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    model = model.to(device=device, dtype=dtype)
    model.eval()
    return model, tokenizer, config


def load_calibration_bias(path: Path | None) -> np.ndarray:
    if path is None:
        return np.zeros(len(ACTIONS), dtype=np.float32)
    config = json.loads((path / "hierarchical_config.json").read_text(encoding="utf-8"))
    bias = np.asarray(config.get("class_bias", np.zeros(len(ACTIONS))), dtype=np.float32)
    if bias.shape != (len(ACTIONS),):
        raise ValueError("Calibration artifact has an invalid class_bias")
    print(f"calibration_loaded={path} bias={bias.round(3).tolist()}")
    return bias


def build_model_and_tokenizer(
    args: argparse.Namespace,
    train_samples: list[dict[str, Any]],
) -> tuple[HierarchicalTransitionClassifier, Any, dict[str, Any]]:
    if args.init_artifact is not None:
        old_config_path = args.init_artifact / "hierarchical_config.json"
        if not old_config_path.exists():
            old_config_path = args.init_artifact / "multimodal_config.json"
        old_config = json.loads(old_config_path.read_text(encoding="utf-8"))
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
            train_samples, args.recent_events, args.max_actions, False
        )
        tokenizer = AutoTokenizer.from_pretrained(
            args.model_name, use_fast=True, trust_remote_code=False
        )
        tokenizer.add_special_tokens({"additional_special_tokens": list(SPECIAL_TOKENS)})
        encoder = AutoModel.from_pretrained(
            args.model_name, trust_remote_code=False, dtype=torch.float32
        )
        encoder.resize_token_embeddings(len(tokenizer))

    model = HierarchicalTransitionClassifier(
        encoder,
        feature_config["categorical_sizes"],
        feature_config["categorical_dims"],
        len(feature_config["numeric_mean"]),
        feature_config["max_actions"],
        feature_config["recent_events"],
        args.dropout,
        args.event_dim,
        args.fusion_dim,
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
        encoder_loaded = sum(name.startswith("encoder.") for name in compatible)
        print(
            f"warm_start={args.init_artifact} loaded={len(compatible)} "
            f"encoder_loaded={encoder_loaded} new_parameters={len(result.missing_keys)} "
            f"skipped={len(source)-len(compatible)}"
        )
    return model, tokenizer, feature_config


def train_model(
    model: HierarchicalTransitionClassifier,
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
    head_parameters = [p for p in model.parameters() if id(p) not in encoder_ids]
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
    if weights is not None:
        weights = weights.to(device)
        print(f"class_weights={weights.detach().cpu().numpy().round(3).tolist()}")
    inherited_bias = load_calibration_bias(args.calibration_artifact)

    best_macro_f1 = -1.0
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        cumulative = 0.0
        window_total = 0.0
        window_components = {name: 0.0 for name in ("action", "global", "group", "within", "transition")}
        window_count = 0
        for step, batch in enumerate(train_loader, start=1):
            batch = batch_to_device(batch, device)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                output = model(**model_inputs(batch))
                loss, components = compute_loss(output, batch["labels"], weights, args)
                scaled_loss = loss / args.grad_accumulation
            scaler.scale(scaled_loss).backward()
            value = float(loss.detach().cpu())
            cumulative += value
            window_total += value
            window_count += 1
            for name, component in components.items():
                window_components[name] += float(component.detach().cpu())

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
                component_text = " ".join(
                    f"{name}={window_components[name]/window_count:.4f}"
                    for name in window_components
                )
                print(
                    f"epoch={epoch}/{args.epochs} step={step}/{len(train_loader)} "
                    f"window_loss={window_total/window_count:.5f} cumulative_loss={cumulative/step:.5f} "
                    f"{component_text} lr={scheduler.get_last_lr()[0]:.3e}"
                )
                window_total = 0.0
                window_count = 0
                for name in window_components:
                    window_components[name] = 0.0

        if valid_loader is not None:
            logits, labels, gates = collect_logits(model, valid_loader, device, use_amp, amp_dtype)
            zero_bias = np.zeros(len(ACTIONS), dtype=np.float32)
            raw_predictions = logits.argmax(axis=1)
            raw_macro = float(f1_score(labels, raw_predictions, average="macro"))
            bias, calibrated_macro = optimize_class_bias(
                logits,
                labels,
                args.calibration_rounds,
                args.calibration_max_abs,
                args.calibration_step,
            )
            calibrated_predictions = (logits + bias[None, :]).argmax(axis=1)
            accuracy = float(accuracy_score(labels, calibrated_predictions))
            print(
                f"epoch={epoch} raw_macro_f1={raw_macro:.6f} "
                f"calibrated_macro_f1={calibrated_macro:.6f} accuracy={accuracy:.6f} "
                f"mean_hierarchy_gate={gates[:,0].mean():.4f} "
                f"mean_transition_gate={gates[:,1].mean():.4f}"
            )
            print(
                classification_report(
                    labels,
                    calibrated_predictions,
                    labels=list(range(len(ACTIONS))),
                    target_names=list(ACTIONS),
                    digits=4,
                    zero_division=0,
                )
            )
            print("confusion_matrix=" + json.dumps(confusion_matrix(labels, calibrated_predictions).tolist()))
            if calibrated_macro > best_macro_f1:
                best_macro_f1 = calibrated_macro
                save_artifact(model, tokenizer, feature_config, args.output_dir, args, bias)
        elif epoch == args.epochs:
            save_artifact(
                model,
                tokenizer,
                feature_config,
                args.output_dir,
                args,
                inherited_bias,
            )


@torch.no_grad()
def predict_probabilities(
    samples: list[dict[str, Any]], model_dir: Path, batch_size: int
) -> np.ndarray:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, config = load_artifact(model_dir, device)
    feature_config = config["feature_config"]
    dataset = HierarchicalDataset(samples, None, feature_config)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
        collate_fn=make_collate(
            tokenizer,
            int(config["max_prompt_length"]),
            int(config["max_history_length"]),
            int(feature_config["recent_events"]),
        ),
    )
    class_bias = torch.tensor(config.get("class_bias", [0.0] * len(ACTIONS)), device=device)
    probabilities: list[np.ndarray] = []
    use_amp = device.type == "cuda"
    for batch in loader:
        batch = batch_to_device(batch, device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            output = model(**model_inputs(batch))
        logits = output["logits"].float() + class_bias.float()
        probabilities.append(torch.softmax(logits, dim=-1).cpu().numpy())
    return np.concatenate(probabilities, axis=0)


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
    parser.add_argument("--mode", choices=("validate", "train-full", "predict"), default="validate")
    parser.add_argument("--model-name", default="microsoft/mdeberta-v3-base")
    parser.add_argument("--output-dir", type=Path, default=Path("./artifacts/mdeberta_09"))
    parser.add_argument("--submission-out", type=Path, default=Path("./output/mdeberta_09.csv"))
    parser.add_argument("--init-artifact", type=Path, default=None)
    parser.add_argument("--calibration-artifact", type=Path, default=None)
    parser.add_argument("--experiment-name", default="09_hierarchical_transition")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--grad-accumulation", type=int, default=16)
    parser.add_argument("--max-prompt-length", type=int, default=192)
    parser.add_argument("--max-history-length", type=int, default=384)
    parser.add_argument("--recent-events", type=int, default=12)
    parser.add_argument("--max-actions", type=int, default=6)
    parser.add_argument("--event-dim", type=int, default=256)
    parser.add_argument("--fusion-dim", type=int, default=384)
    parser.add_argument("--encoder-lr", type=float, default=2e-5)
    parser.add_argument("--head-lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.06)
    parser.add_argument("--label-smoothing", type=float, default=0.03)
    parser.add_argument(
        "--class-weight",
        choices=("none", "balanced", "sqrt_balanced", "effective_number"),
        default="sqrt_balanced",
    )
    parser.add_argument("--effective-beta", type=float, default=0.9999)
    parser.add_argument("--focal-gamma", type=float, default=1.5)
    parser.add_argument("--global-aux-weight", type=float, default=0.2)
    parser.add_argument("--group-loss-weight", type=float, default=0.25)
    parser.add_argument("--within-group-weight", type=float, default=0.5)
    parser.add_argument("--transition-weight", type=float, default=0.2)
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
        raise RuntimeError("Experiment-09 training requires a CUDA GPU")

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
    collate = make_collate(
        tokenizer,
        args.max_prompt_length,
        args.max_history_length,
        args.recent_events,
    )
    print(
        f"mode={args.mode} train_rows={len(train_samples):,} valid_rows={len(valid_samples):,} "
        f"prompt_length={args.max_prompt_length} history_length={args.max_history_length} "
        f"recent_events={args.recent_events}"
    )
    train_loader = DataLoader(
        HierarchicalDataset(train_samples, train_labels, feature_config),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate,
    )
    valid_loader = None
    if valid_samples:
        valid_loader = DataLoader(
            HierarchicalDataset(valid_samples, valid_labels, feature_config),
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
