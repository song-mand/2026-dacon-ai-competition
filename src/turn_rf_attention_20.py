"""Experiment 20: one-pass turn attention with an OOF random-forest expert.

The mDeBERTa encoder runs once over a manually segmented sequence containing
the current prompt and recent history turns. Current-prompt hidden states form
the attention query; pooled history-turn states form keys and values. A random
forest trained on compact structured/hashed lexical features supplies 14 OOF
probabilities during neural training and full-train probabilities at inference.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import time
import zlib
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
from safetensors.torch import load_file, save_file
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from mdeberta_06_multimodal import (
    ACTIONS,
    ACTION_GROUPS,
    ACTION_TO_ID,
    ACTION_TO_LABEL,
    LABEL_TO_GROUP,
    amp_settings,
    batch_to_device,
    build_feature_config,
    class_weights,
    configure_partial_encoder_training,
    current_prompt,
    focal_cross_entropy,
    load_jsonl,
    load_labels,
    raw_features,
    safe_list,
    session_id,
    set_frozen_encoder_eval,
    set_seed,
)
from rf_04_context_meta import metadata_features, result_status


WORD_PATTERN = re.compile(r"[A-Za-z_][A-Za-z0-9_.:/\\-]*|[가-힣]+")
STATUS_TO_ID = {"none": 0, "success": 1, "failed": 2, "other": 3}
EPSILON = 1e-6


def action_labels(samples: list[dict[str, Any]], label_map: dict[str, str]) -> np.ndarray:
    return np.asarray(
        [ACTION_TO_LABEL[label_map[str(sample.get("id", ""))]] for sample in samples],
        dtype=np.int64,
    )


def sample_groups(samples: list[dict[str, Any]]) -> np.ndarray:
    return np.asarray([session_id(str(sample.get("id", ""))) for sample in samples])


def hashed_lexical_features(text: str, word_bins: int, bigram_bins: int) -> dict[str, float]:
    words = [match.group(0).lower() for match in WORD_PATTERN.finditer(text)][:160]
    features: dict[str, float] = {}
    normalizer = max(1.0, float(len(words)))
    for word in words:
        bucket = zlib.crc32(word.encode("utf-8")) % word_bins
        key = f"num:prompt_word_hash:{bucket}"
        features[key] = features.get(key, 0.0) + 1.0 / normalizer
    for left, right in zip(words, words[1:]):
        bucket = zlib.crc32(f"{left}\0{right}".encode("utf-8")) % bigram_bins
        key = f"num:prompt_bigram_hash:{bucket}"
        features[key] = features.get(key, 0.0) + 1.0 / normalizer
    lowered = text.lower()
    for symbol, name in (
        ("?", "question"),
        ("/", "slash"),
        ("\\", "backslash"),
        (".", "dot"),
        ("`", "backtick"),
        ("$", "dollar"),
    ):
        features[f"num:prompt_symbol:{name}"] = float(lowered.count(symbol))
    return features


def rf_feature_dict(
    sample: dict[str, Any], word_bins: int, bigram_bins: int
) -> dict[str, str | float]:
    features = dict(metadata_features(sample))
    features.update(
        hashed_lexical_features(current_prompt(sample), word_bins, bigram_bins)
    )
    return features


def aligned_probabilities(classifier: RandomForestClassifier, matrix: np.ndarray) -> np.ndarray:
    raw = classifier.predict_proba(matrix)
    probabilities = np.full((matrix.shape[0], len(ACTIONS)), EPSILON, dtype=np.float32)
    for column, label in enumerate(classifier.classes_):
        probabilities[:, int(label)] = raw[:, column].astype(np.float32, copy=False)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    return probabilities


def make_rf(args: argparse.Namespace, seed: int) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=args.rf_estimators,
        max_depth=None if args.rf_max_depth <= 0 else args.rf_max_depth,
        min_samples_leaf=args.rf_min_samples_leaf,
        max_features="sqrt",
        class_weight="balanced_subsample",
        bootstrap=True,
        n_jobs=args.rf_jobs,
        random_state=seed,
        verbose=0,
    )


def fit_rf_expert(
    train_samples: list[dict[str, Any]],
    train_labels: np.ndarray,
    groups: np.ndarray,
    other_samples: list[dict[str, Any]] | None,
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any]]:
    started = time.monotonic()
    vectorizer = DictVectorizer(sparse=False, dtype=np.float32)
    train_matrix = vectorizer.fit_transform(
        [rf_feature_dict(sample, args.rf_word_bins, args.rf_bigram_bins) for sample in train_samples]
    ).astype(np.float32, copy=False)
    other_matrix = (
        vectorizer.transform(
            [rf_feature_dict(sample, args.rf_word_bins, args.rf_bigram_bins) for sample in other_samples]
        ).astype(np.float32, copy=False)
        if other_samples is not None
        else None
    )
    splitter = GroupKFold(
        n_splits=args.rf_folds, shuffle=True, random_state=args.seed
    )
    oof = np.zeros((len(train_samples), len(ACTIONS)), dtype=np.float32)
    for fold, (fit_rows, held_rows) in enumerate(
        splitter.split(train_matrix, train_labels, groups=groups), start=1
    ):
        classifier = make_rf(args, args.seed + fold)
        classifier.fit(train_matrix[fit_rows], train_labels[fit_rows])
        oof[held_rows] = aligned_probabilities(classifier, train_matrix[held_rows])
        fold_macro = f1_score(
            train_labels[held_rows],
            oof[held_rows].argmax(axis=1),
            labels=np.arange(len(ACTIONS)),
            average="macro",
            zero_division=0,
        )
        print(
            f"rf_fold={fold}/{args.rf_folds} train={len(fit_rows):,} "
            f"held={len(held_rows):,} macro_f1={fold_macro:.6f} "
            f"elapsed_min={(time.monotonic()-started)/60:.1f}"
        )
    full_classifier = make_rf(args, args.seed + 10_000)
    full_classifier.fit(train_matrix, train_labels)
    other_probabilities = (
        aligned_probabilities(full_classifier, other_matrix)
        if other_matrix is not None
        else None
    )
    oof_macro = f1_score(
        train_labels,
        oof.argmax(axis=1),
        labels=np.arange(len(ACTIONS)),
        average="macro",
        zero_division=0,
    )
    print(
        f"rf_oof_macro_f1={oof_macro:.6f} features={train_matrix.shape[1]} "
        f"elapsed_min={(time.monotonic()-started)/60:.1f}"
    )
    artifact = {
        "schema_version": 1,
        "experiment": "20_structured_hashed_random_forest",
        "actions": ACTIONS,
        "vectorizer": vectorizer,
        "classifier": full_classifier,
        "word_bins": args.rf_word_bins,
        "bigram_bins": args.rf_bigram_bins,
        "oof_macro_f1": float(oof_macro),
    }
    return oof, other_probabilities, artifact


def predict_rf(samples: list[dict[str, Any]], artifact: dict[str, Any]) -> np.ndarray:
    matrix = artifact["vectorizer"].transform(
        [
            rf_feature_dict(sample, int(artifact["word_bins"]), int(artifact["bigram_bins"]))
            for sample in samples
        ]
    ).astype(np.float32, copy=False)
    return aligned_probabilities(artifact["classifier"], matrix)


def serialize_history_events(sample: dict[str, Any], max_events: int) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    history = [event for event in safe_list(sample.get("history")) if isinstance(event, dict)]
    for recency, event in enumerate(reversed(history[-max_events:])):
        if event.get("role") == "user":
            result.append(
                {
                    "text": "[HIST_USER] " + str(event.get("content", ""))[:1000],
                    "role": 1,
                    "action": 0,
                    "status": 0,
                    "recency": recency,
                }
            )
        elif event.get("role") == "assistant_action":
            name = str(event.get("name", ""))
            summary = str(event.get("result_summary", ""))
            args_text = json.dumps(
                event.get("args", {}), ensure_ascii=False, sort_keys=True
            )[:500]
            result.append(
                {
                    "text": f"[HIST_ACTION] {name} [ARGS] {args_text} [RESULT] {summary[:700]}",
                    "role": 2,
                    "action": ACTION_TO_ID.get(name, 0),
                    "status": STATUS_TO_ID[result_status(summary)],
                    "recency": recency,
                }
            )
    return result[:max_events]


class TurnRFDataset(Dataset):
    def __init__(
        self,
        samples: list[dict[str, Any]],
        labels: np.ndarray | None,
        rf_probabilities: np.ndarray,
        feature_config: dict[str, Any],
    ) -> None:
        if len(samples) != len(rf_probabilities):
            raise ValueError("RF probability row count does not match samples")
        self.samples = samples
        self.labels = labels
        self.rf_probabilities = rf_probabilities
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
            int(self.config["max_actions"]),
        )
        item: dict[str, Any] = {
            "current_text": current_prompt(sample),
            "events": serialize_history_events(sample, int(self.config["max_events"])),
            "categorical": categorical,
            "numeric": (numeric - self.mean) / self.std,
            "action_sequence": action_sequence,
            "rf_probabilities": self.rf_probabilities[index],
            "id": str(sample.get("id", "")),
        }
        if self.labels is not None:
            item["label"] = int(self.labels[index])
        return item


def make_segment_collate(
    tokenizer: Any,
    max_length: int,
    max_current_length: int,
    max_event_length: int,
    max_events: int,
):
    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id
    pad_id = tokenizer.pad_token_id
    if cls_id is None:
        cls_id = tokenizer.bos_token_id
    if sep_id is None:
        sep_id = tokenizer.eos_token_id
    if pad_id is None:
        pad_id = 0
    if cls_id is None or sep_id is None:
        raise ValueError("Tokenizer needs CLS/BOS and SEP/EOS tokens")

    def collate(items: list[dict[str, Any]]) -> dict[str, Any]:
        current_tokens = tokenizer(
            [item["current_text"] for item in items],
            add_special_tokens=False,
            truncation=True,
            max_length=max_current_length,
        )["input_ids"]
        flattened = [event["text"] for item in items for event in item["events"]]
        encoded_events = (
            tokenizer(
                flattened,
                add_special_tokens=False,
                truncation=True,
                max_length=max_event_length,
            )["input_ids"]
            if flattened
            else []
        )
        cursor = 0
        rows: list[list[int]] = []
        segments: list[list[int]] = []
        current_masks: list[list[bool]] = []
        event_roles = torch.zeros((len(items), max_events), dtype=torch.long)
        event_actions = torch.zeros((len(items), max_events), dtype=torch.long)
        event_statuses = torch.zeros((len(items), max_events), dtype=torch.long)
        event_mask = torch.zeros((len(items), max_events), dtype=torch.bool)
        for row, (item, prompt_ids) in enumerate(zip(items, current_tokens, strict=True)):
            ids = [int(cls_id), *prompt_ids, int(sep_id)]
            segment_ids = [0] * len(ids)
            prompt_mask = [True] * len(ids)
            for event_index, event in enumerate(item["events"][:max_events]):
                event_ids = encoded_events[cursor]
                cursor += 1
                available = max_length - len(ids) - 1
                if available <= 0:
                    continue
                event_ids = event_ids[:available]
                if not event_ids:
                    continue
                ids.extend(event_ids)
                ids.append(int(sep_id))
                segment_ids.extend([event_index + 1] * (len(event_ids) + 1))
                prompt_mask.extend([False] * (len(event_ids) + 1))
                event_roles[row, event_index] = int(event["role"])
                event_actions[row, event_index] = int(event["action"])
                event_statuses[row, event_index] = int(event["status"])
                event_mask[row, event_index] = True
            rows.append(ids[:max_length])
            segments.append(segment_ids[:max_length])
            current_masks.append(prompt_mask[:max_length])
        width = min(max_length, max(len(row) for row in rows))
        input_ids = torch.full((len(items), width), int(pad_id), dtype=torch.long)
        attention_mask = torch.zeros((len(items), width), dtype=torch.long)
        segment_ids = torch.full((len(items), width), -1, dtype=torch.long)
        current_token_mask = torch.zeros((len(items), width), dtype=torch.bool)
        for row, ids in enumerate(rows):
            length = min(width, len(ids))
            input_ids[row, :length] = torch.tensor(ids[:length], dtype=torch.long)
            attention_mask[row, :length] = 1
            segment_ids[row, :length] = torch.tensor(segments[row][:length], dtype=torch.long)
            current_token_mask[row, :length] = torch.tensor(
                current_masks[row][:length], dtype=torch.bool
            )
        batch: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "segment_ids": segment_ids,
            "current_token_mask": current_token_mask,
            "event_roles": event_roles,
            "event_actions": event_actions,
            "event_statuses": event_statuses,
            "event_mask": event_mask,
            "categorical": torch.tensor(
                [item["categorical"] for item in items], dtype=torch.long
            ),
            "numeric": torch.tensor(
                np.stack([item["numeric"] for item in items]), dtype=torch.float32
            ),
            "action_sequence": torch.tensor(
                np.stack([item["action_sequence"] for item in items]), dtype=torch.long
            ),
            "rf_probabilities": torch.tensor(
                np.stack([item["rf_probabilities"] for item in items]), dtype=torch.float32
            ),
            "ids": [item["id"] for item in items],
        }
        if "label" in items[0]:
            batch["labels"] = torch.tensor(
                [item["label"] for item in items], dtype=torch.long
            )
        return batch

    return collate


class TurnRFAttentionClassifier(nn.Module):
    def __init__(
        self,
        encoder: nn.Module,
        categorical_sizes: list[int],
        categorical_dims: list[int],
        num_numeric: int,
        max_actions: int,
        max_events: int,
        attention_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.max_events = max_events
        hidden_size = int(encoder.config.hidden_size)
        self.current_projection = nn.Sequential(
            nn.Linear(hidden_size, attention_dim),
            nn.LayerNorm(attention_dim),
            nn.GELU(),
        )
        self.event_projection = nn.Linear(hidden_size, attention_dim)
        self.event_role = nn.Embedding(3, attention_dim, padding_idx=0)
        self.event_action = nn.Embedding(len(ACTIONS) + 1, attention_dim, padding_idx=0)
        self.event_status = nn.Embedding(len(STATUS_TO_ID), attention_dim, padding_idx=0)
        self.event_recency = nn.Embedding(max_events, attention_dim)
        self.event_norm = nn.LayerNorm(attention_dim)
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
        self.cross_norm = nn.LayerNorm(attention_dim)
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
        self.rf_branch = nn.Sequential(
            nn.LayerNorm(len(ACTIONS)),
            nn.Linear(len(ACTIONS), 64),
            nn.GELU(),
        )
        structured_dim = sum(categorical_dims) + 64 + 32 + 64
        fusion_dim = attention_dim * 3 + structured_dim
        self.fusion = nn.Sequential(
            nn.LayerNorm(fusion_dim),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, 384),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(384, len(ACTIONS))
        self.group_classifier = nn.Linear(384, len(ACTION_GROUPS))
        self.rf_logit_scale = nn.Parameter(torch.zeros(len(ACTIONS)))

    @staticmethod
    def masked_mean(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        weights = mask.unsqueeze(-1).to(hidden.dtype)
        return (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        segment_ids: torch.Tensor,
        current_token_mask: torch.Tensor,
        event_roles: torch.Tensor,
        event_actions: torch.Tensor,
        event_statuses: torch.Tensor,
        event_mask: torch.Tensor,
        categorical: torch.Tensor,
        numeric: torch.Tensor,
        action_sequence: torch.Tensor,
        rf_probabilities: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        hidden = self.encoder(
            input_ids=input_ids, attention_mask=attention_mask
        ).last_hidden_state
        current_state = self.current_projection(
            self.masked_mean(hidden, current_token_mask)
        )
        event_states = []
        for event_index in range(self.max_events):
            event_states.append(
                self.masked_mean(hidden, segment_ids.eq(event_index + 1))
            )
        event_content = torch.stack(event_states, dim=1)
        positions = torch.arange(self.max_events, device=hidden.device).unsqueeze(0)
        events = self.event_norm(
            self.event_projection(event_content)
            + self.event_role(event_roles)
            + self.event_action(event_actions)
            + self.event_status(event_statuses)
            + self.event_recency(positions)
        )
        original_padding = ~event_mask
        safe_padding = original_padding.clone()
        no_events = original_padding.all(dim=1)
        safe_padding[no_events, 0] = False
        events = self.event_encoder(events, src_key_padding_mask=safe_padding)
        valid = event_mask.unsqueeze(-1).to(events.dtype)
        history_state = (events * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
        cross_state, _ = self.cross_attention(
            current_state.unsqueeze(1),
            events,
            events,
            key_padding_mask=safe_padding,
            need_weights=False,
        )
        cross_state = self.cross_norm(current_state + cross_state.squeeze(1))
        history_state = history_state * (~no_events).unsqueeze(-1).to(events.dtype)
        cross_state = torch.where(no_events.unsqueeze(-1), current_state, cross_state)

        categorical_state = torch.cat(
            [
                embedding(categorical[:, index])
                for index, embedding in enumerate(self.categorical_embeddings)
            ],
            dim=-1,
        )
        numeric_state = self.numeric_mlp(numeric)
        action_positions = torch.arange(
            action_sequence.shape[1], device=action_sequence.device
        ).unsqueeze(0)
        action_state = self.action_embedding(action_sequence) + self.action_position(
            action_positions
        )
        action_padding = action_sequence.eq(0)
        safe_action_padding = action_padding.clone()
        all_action_padding = safe_action_padding.all(dim=1)
        safe_action_padding[all_action_padding, 0] = False
        action_state = self.action_encoder(
            action_state, src_key_padding_mask=safe_action_padding
        )
        action_valid = (~action_padding).unsqueeze(-1).to(action_state.dtype)
        action_state = (action_state * action_valid).sum(dim=1) / action_valid.sum(
            dim=1
        ).clamp_min(1.0)

        log_rf = torch.log(rf_probabilities.clamp_min(EPSILON))
        centered_log_rf = log_rf - log_rf.mean(dim=-1, keepdim=True)
        rf_state = self.rf_branch(centered_log_rf)
        fused = self.fusion(
            torch.cat(
                (
                    current_state,
                    history_state,
                    cross_state,
                    categorical_state,
                    numeric_state,
                    action_state,
                    rf_state,
                ),
                dim=-1,
            )
        )
        neural_logits = self.classifier(fused)
        logits = neural_logits + torch.tanh(self.rf_logit_scale).unsqueeze(0) * centered_log_rf
        return {
            "logits": logits,
            "group_logits": self.group_classifier(fused),
            "rf_scale": torch.tanh(self.rf_logit_scale),
        }


MODEL_INPUT_KEYS = (
    "input_ids",
    "attention_mask",
    "segment_ids",
    "current_token_mask",
    "event_roles",
    "event_actions",
    "event_statuses",
    "event_mask",
    "categorical",
    "numeric",
    "action_sequence",
    "rf_probabilities",
)


def model_inputs(batch: dict[str, Any]) -> dict[str, torch.Tensor]:
    return {key: batch[key] for key in MODEL_INPUT_KEYS}


def soft_macro_f1_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    probabilities = torch.softmax(logits.float(), dim=-1)
    targets = nn.functional.one_hot(labels, num_classes=len(ACTIONS)).float()
    true_positive = (probabilities * targets).sum(dim=0)
    false_positive = (probabilities * (1.0 - targets)).sum(dim=0)
    false_negative = ((1.0 - probabilities) * targets).sum(dim=0)
    score = (2.0 * true_positive + EPSILON) / (
        2.0 * true_positive + false_positive + false_negative + EPSILON
    )
    present = targets.sum(dim=0) > 0
    return 1.0 - score[present].mean()


def compute_loss(
    output: dict[str, torch.Tensor],
    labels: torch.Tensor,
    weights: torch.Tensor | None,
    args: argparse.Namespace,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    action = focal_cross_entropy(
        output["logits"], labels, weights, args.focal_gamma, args.label_smoothing
    )
    groups = LABEL_TO_GROUP.to(labels.device)[labels]
    group = nn.functional.cross_entropy(output["group_logits"], groups)
    macro = soft_macro_f1_loss(output["logits"], labels)
    total = action + args.group_loss_weight * group + args.soft_macro_weight * macro
    return total, {"action": action, "group": group, "soft_macro": macro}


@torch.no_grad()
def collect_logits(
    model: TurnRFAttentionClassifier,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    for batch in loader:
        batch = batch_to_device(batch, device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            output = model(**model_inputs(batch))
        logits.append(output["logits"].float().cpu().numpy())
        if "labels" in batch:
            labels.append(batch["labels"].cpu().numpy())
    return np.concatenate(logits), np.concatenate(labels) if labels else np.empty(0, np.int64)


def macro_f1_from_logits(
    logits: np.ndarray, labels: np.ndarray, bias: np.ndarray
) -> float:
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


def artifact_config(
    feature_config: dict[str, Any],
    args: argparse.Namespace,
    metrics: dict[str, Any],
    class_bias: np.ndarray,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "experiment": "20_turn_rf_attention",
        "actions": ACTIONS,
        "feature_config": feature_config,
        "max_length": args.max_length,
        "max_current_length": args.max_current_length,
        "max_event_length": args.max_event_length,
        "attention_dim": args.attention_dim,
        "dropout": args.dropout,
        "train_last_encoder_layers": args.train_last_encoder_layers,
        "class_bias": class_bias.tolist(),
        "valid_size": args.valid_size,
        "seed": args.seed,
        "validation": metrics,
        "state_dtype": "float16",
    }


def save_artifact(
    model: TurnRFAttentionClassifier,
    tokenizer: Any,
    feature_config: dict[str, Any],
    rf_artifact: dict[str, Any],
    output_dir: Path,
    args: argparse.Namespace,
    metrics: dict[str, Any],
    class_bias: np.ndarray | None = None,
) -> None:
    if class_bias is None:
        class_bias = np.asarray(
            getattr(args, "inherited_class_bias", [0.0] * len(ACTIONS)),
            dtype=np.float32,
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(output_dir / "tokenizer")
    model.encoder.config.save_pretrained(output_dir / "encoder_config")
    (output_dir / "turn_rf_config.json").write_text(
        json.dumps(
            artifact_config(feature_config, args, metrics, class_bias),
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    state: dict[str, torch.Tensor] = {}
    for name, tensor in model.state_dict().items():
        value = tensor.detach().cpu()
        if value.is_floating_point():
            value = value.to(torch.float16)
        state[name] = value.contiguous()
    save_file(state, output_dir / "model.safetensors")
    joblib.dump(rf_artifact, output_dir / "rf_expert.joblib", compress=3)
    print(
        f"artifact_saved={output_dir} model_mb="
        f"{(output_dir/'model.safetensors').stat().st_size/(1024*1024):.1f} "
        f"rf_mb={(output_dir/'rf_expert.joblib').stat().st_size/(1024*1024):.1f}"
    )


def build_model_and_tokenizer(
    args: argparse.Namespace, train_samples: list[dict[str, Any]]
) -> tuple[TurnRFAttentionClassifier, Any, dict[str, Any]]:
    if args.init_artifact is None:
        raise ValueError("Experiment 20 requires an offline --init-artifact")
    config_path = args.init_artifact / "turn_rf_config.json"
    old_config_path = config_path
    if not old_config_path.is_file():
        old_config_path = args.init_artifact / "hierarchical_config.json"
    if not old_config_path.is_file():
        old_config_path = args.init_artifact / "multimodal_config.json"
    old_config = json.loads(old_config_path.read_text(encoding="utf-8"))
    args.inherited_class_bias = old_config.get(
        "class_bias", [0.0] * len(ACTIONS)
    )
    feature_config = build_feature_config(
        train_samples, args.max_events, args.max_actions, False
    )
    feature_config["max_events"] = args.max_events
    tokenizer = AutoTokenizer.from_pretrained(
        args.init_artifact / "tokenizer", local_files_only=True, use_fast=True
    )
    encoder_config = AutoConfig.from_pretrained(
        args.init_artifact / "encoder_config", local_files_only=True
    )
    encoder = AutoModel.from_config(encoder_config, trust_remote_code=False)
    model = TurnRFAttentionClassifier(
        encoder,
        feature_config["categorical_sizes"],
        feature_config["categorical_dims"],
        len(feature_config["numeric_mean"]),
        int(feature_config["max_actions"]),
        int(feature_config["max_events"]),
        args.attention_dim,
        args.dropout,
    )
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
    if encoder_loaded == 0:
        raise ValueError("Warm start did not load any encoder weights")
    return model, tokenizer, feature_config


def load_artifact(
    model_dir: Path, device: torch.device
) -> tuple[TurnRFAttentionClassifier, Any, dict[str, Any], dict[str, Any]]:
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    config = json.loads((model_dir / "turn_rf_config.json").read_text(encoding="utf-8"))
    feature_config = config["feature_config"]
    tokenizer = AutoTokenizer.from_pretrained(
        model_dir / "tokenizer", local_files_only=True, use_fast=True
    )
    encoder_config = AutoConfig.from_pretrained(
        model_dir / "encoder_config", local_files_only=True
    )
    encoder = AutoModel.from_config(encoder_config, trust_remote_code=False)
    model = TurnRFAttentionClassifier(
        encoder,
        feature_config["categorical_sizes"],
        feature_config["categorical_dims"],
        len(feature_config["numeric_mean"]),
        int(feature_config["max_actions"]),
        int(feature_config["max_events"]),
        int(config["attention_dim"]),
        float(config["dropout"]),
    )
    model.load_state_dict(load_file(model_dir / "model.safetensors", device="cpu"), strict=True)
    model = model.to(
        device=device, dtype=torch.float16 if device.type == "cuda" else torch.float32
    ).eval()
    rf_artifact = joblib.load(model_dir / "rf_expert.joblib")
    return model, tokenizer, config, rf_artifact


def train_model(
    model: TurnRFAttentionClassifier,
    tokenizer: Any,
    feature_config: dict[str, Any],
    rf_artifact: dict[str, Any],
    train_loader: DataLoader,
    valid_loader: DataLoader | None,
    train_labels: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
) -> None:
    model.to(device)
    configure_partial_encoder_training(model.encoder, args.train_last_encoder_layers)
    if hasattr(model.encoder.config, "use_cache"):
        model.encoder.config.use_cache = False
    encoder_parameters = [parameter for parameter in model.encoder.parameters() if parameter.requires_grad]
    encoder_ids = {id(parameter) for parameter in model.encoder.parameters()}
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
        optimizer, int(total_updates * args.warmup_ratio), total_updates
    )
    use_amp, amp_dtype = amp_settings(device, args.precision)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)
    weights = class_weights(train_labels, args.class_weight)
    if weights is not None:
        weights = weights.to(device)
        print(f"class_weights={weights.cpu().numpy().round(3).tolist()}")
    best_macro = -1.0
    optimizer.zero_grad(set_to_none=True)
    started = time.monotonic()
    for epoch in range(1, args.epochs + 1):
        model.train()
        set_frozen_encoder_eval(model.encoder, args.train_last_encoder_layers)
        total_loss = 0.0
        window_loss = 0.0
        window_parts = {name: 0.0 for name in ("action", "group", "soft_macro")}
        window_count = 0
        for step, batch in enumerate(train_loader, start=1):
            batch = batch_to_device(batch, device)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                output = model(**model_inputs(batch))
                loss, parts = compute_loss(output, batch["labels"], weights, args)
            scaler.scale(loss / args.grad_accumulation).backward()
            value = float(loss.detach())
            total_loss += value
            window_loss += value
            window_count += 1
            for name, part in parts.items():
                window_parts[name] += float(part.detach())
            if step % args.grad_accumulation == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                scale_before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if not scaler.is_enabled() or scaler.get_scale() >= scale_before:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            if step % args.log_steps == 0 or step == len(train_loader):
                elapsed = time.monotonic() - started
                eta = elapsed / max(1, (epoch - 1) * len(train_loader) + step) * (
                    args.epochs * len(train_loader) - ((epoch - 1) * len(train_loader) + step)
                )
                parts_text = " ".join(
                    f"{name}={window_parts[name]/window_count:.4f}" for name in window_parts
                )
                print(
                    f"epoch={epoch}/{args.epochs} step={step}/{len(train_loader)} "
                    f"window_loss={window_loss/window_count:.5f} "
                    f"cumulative_loss={total_loss/step:.5f} {parts_text} "
                    f"lr_encoder={scheduler.get_last_lr()[0]:.3e} "
                    f"elapsed_min={elapsed/60:.1f} eta_min={eta/60:.1f}"
                )
                window_loss = 0.0
                window_count = 0
                for name in window_parts:
                    window_parts[name] = 0.0
        metrics: dict[str, Any] = {
            "epoch": epoch,
            "train_loss": total_loss / max(1, len(train_loader)),
            "rf_oof_macro_f1": rf_artifact.get("oof_macro_f1"),
        }
        if valid_loader is not None:
            logits, labels = collect_logits(model, valid_loader, device, use_amp, amp_dtype)
            raw_predictions = logits.argmax(axis=1)
            raw_macro = macro_f1_from_logits(
                logits, labels, np.zeros(len(ACTIONS), dtype=np.float32)
            )
            class_bias, calibrated_macro = optimize_class_bias(
                logits,
                labels,
                args.calibration_rounds,
                args.calibration_max_abs,
                args.calibration_step,
            )
            predictions = (logits + class_bias[None, :]).argmax(axis=1)
            accuracy = accuracy_score(labels, predictions)
            metrics.update(
                {
                    "raw_macro_f1": float(raw_macro),
                    "calibrated_macro_f1": float(calibrated_macro),
                    "accuracy": float(accuracy),
                }
            )
            print(
                f"epoch_end={epoch}/{args.epochs} raw_macro_f1={raw_macro:.6f} "
                f"calibrated_macro_f1={calibrated_macro:.6f} accuracy={accuracy:.6f} "
                f"class_bias={class_bias.round(3).tolist()} rf_scale="
                f"{model.rf_logit_scale.detach().tanh().cpu().numpy().round(3).tolist()}"
            )
            print(
                classification_report(
                    labels,
                    predictions,
                    labels=np.arange(len(ACTIONS)),
                    target_names=ACTIONS,
                    digits=4,
                    zero_division=0,
                )
            )
            if calibrated_macro > best_macro:
                best_macro = float(calibrated_macro)
                save_artifact(
                    model,
                    tokenizer,
                    feature_config,
                    rf_artifact,
                    args.output_dir,
                    args,
                    metrics,
                    class_bias,
                )
        elif epoch == args.epochs:
            save_artifact(
                model, tokenizer, feature_config, rf_artifact, args.output_dir, args, metrics
            )


def calibrate_saved_artifact(args: argparse.Namespace) -> None:
    samples = load_jsonl(args.data_dir / "train.jsonl", limit=args.limit)
    label_map = load_labels(args.data_dir / "train_labels.csv")
    labels = action_labels(samples, label_map)
    groups = sample_groups(samples)
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=args.valid_size, random_state=args.seed
    )
    _, valid_rows = next(splitter.split(samples, labels, groups=groups))
    valid_samples = [samples[index] for index in valid_rows]
    valid_labels = labels[valid_rows]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, config, rf_artifact = load_artifact(args.model_dir, device)
    rf_probabilities = predict_rf(valid_samples, rf_artifact)
    feature_config = config["feature_config"]
    loader = DataLoader(
        TurnRFDataset(valid_samples, valid_labels, rf_probabilities, feature_config),
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=make_segment_collate(
            tokenizer,
            int(config["max_length"]),
            int(config["max_current_length"]),
            int(config["max_event_length"]),
            int(feature_config["max_events"]),
        ),
    )
    use_amp, amp_dtype = amp_settings(device, args.precision)
    logits, collected_labels = collect_logits(
        model, loader, device, use_amp, amp_dtype
    )
    if not np.array_equal(valid_labels, collected_labels):
        raise RuntimeError("Calibration validation row order mismatch")
    raw_macro = macro_f1_from_logits(
        logits, valid_labels, np.zeros(len(ACTIONS), dtype=np.float32)
    )
    bias, calibrated_macro = optimize_class_bias(
        logits,
        valid_labels,
        args.calibration_rounds,
        args.calibration_max_abs,
        args.calibration_step,
    )
    predictions = (logits + bias[None, :]).argmax(axis=1)
    accuracy = accuracy_score(valid_labels, predictions)
    config["class_bias"] = bias.tolist()
    validation = dict(config.get("validation", {}))
    validation.update(
        {
            "raw_macro_f1": raw_macro,
            "calibrated_macro_f1": calibrated_macro,
            "calibrated_accuracy": float(accuracy),
        }
    )
    config["validation"] = validation
    (args.model_dir / "turn_rf_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"calibration_saved={args.model_dir} raw_macro_f1={raw_macro:.6f} "
        f"calibrated_macro_f1={calibrated_macro:.6f} accuracy={accuracy:.6f} "
        f"class_bias={bias.round(3).tolist()}"
    )
    print(
        classification_report(
            valid_labels,
            predictions,
            labels=np.arange(len(ACTIONS)),
            target_names=ACTIONS,
            digits=4,
            zero_division=0,
        )
    )


@torch.no_grad()
def predict_probabilities(
    samples: list[dict[str, Any]], model_dir: Path, batch_size: int
) -> np.ndarray:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, config, rf_artifact = load_artifact(model_dir, device)
    rf_probabilities = predict_rf(samples, rf_artifact)
    feature_config = config["feature_config"]
    dataset = TurnRFDataset(samples, None, rf_probabilities, feature_config)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
        collate_fn=make_segment_collate(
            tokenizer,
            int(config["max_length"]),
            int(config["max_current_length"]),
            int(config["max_event_length"]),
            int(feature_config["max_events"]),
        ),
    )
    use_amp, amp_dtype = amp_settings(device, "fp16")
    logits, _ = collect_logits(model, loader, device, use_amp, amp_dtype)
    bias = np.asarray(config.get("class_bias", [0.0] * len(ACTIONS)), dtype=np.float32)
    shifted = logits + bias[None, :]
    shifted -= shifted.max(axis=1, keepdims=True)
    probabilities = np.exp(shifted)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    return probabilities.astype(np.float32)


def write_submission(model_dir: Path, data_dir: Path, output_path: Path, batch_size: int) -> None:
    samples = load_jsonl(data_dir / "test.jsonl")
    probabilities = predict_probabilities(samples, model_dir, batch_size)
    predictions = probabilities.argmax(axis=1)
    mapping = {
        str(sample.get("id", "")): ACTIONS[int(prediction)]
        for sample, prediction in zip(samples, predictions, strict=True)
    }
    with (data_dir / "sample_submission.csv").open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["id", "action"])
        writer.writeheader()
        for row in rows:
            writer.writerow({"id": row["id"], "action": mapping[row["id"]]})
    print(f"submission_saved={output_path} rows={len(rows):,}")


def validate_args(args: argparse.Namespace) -> None:
    if args.mode in {"validate", "train-full"} and args.init_artifact is None:
        raise ValueError("--init-artifact is required for training")
    if args.max_current_length + 3 > args.max_length:
        raise ValueError("--max-current-length leaves no room for history")
    if args.attention_dim % 4:
        raise ValueError("--attention-dim must be divisible by 4")
    if args.rf_folds < 2:
        raise ValueError("--rf-folds must be at least 2")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("validate", "train-full", "calibrate", "predict"))
    parser.add_argument("--data-dir", type=Path, default=Path("./data"))
    parser.add_argument("--init-artifact", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("./artifacts/turn_rf_attention_20"))
    parser.add_argument("--model-dir", type=Path, default=Path("./artifacts/turn_rf_attention_20"))
    parser.add_argument("--submission-out", type=Path, default=Path("./output/turn_rf_attention_20.csv"))
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--grad-accumulation", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--max-current-length", type=int, default=192)
    parser.add_argument("--max-event-length", type=int, default=96)
    parser.add_argument("--max-events", type=int, default=6)
    parser.add_argument("--max-actions", type=int, default=6)
    parser.add_argument("--attention-dim", type=int, default=192)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--train-last-encoder-layers", type=int, default=4)
    parser.add_argument("--encoder-lr", type=float, default=7e-6)
    parser.add_argument("--head-lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--class-weight", choices=("none", "balanced", "sqrt_balanced"), default="sqrt_balanced")
    parser.add_argument("--focal-gamma", type=float, default=1.0)
    parser.add_argument("--label-smoothing", type=float, default=0.03)
    parser.add_argument("--group-loss-weight", type=float, default=0.1)
    parser.add_argument("--soft-macro-weight", type=float, default=0.05)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--precision", choices=("auto", "fp16", "bf16", "fp32"), default="fp16")
    parser.add_argument("--valid-size", type=float, default=0.2)
    parser.add_argument("--calibration-rounds", type=int, default=2)
    parser.add_argument("--calibration-max-abs", type=float, default=0.6)
    parser.add_argument("--calibration-step", type=float, default=0.1)
    parser.add_argument("--rf-folds", type=int, default=5)
    parser.add_argument("--rf-estimators", type=int, default=160)
    parser.add_argument("--rf-max-depth", type=int, default=18)
    parser.add_argument("--rf-min-samples-leaf", type=int, default=4)
    parser.add_argument("--rf-word-bins", type=int, default=128)
    parser.add_argument("--rf-bigram-bins", type=int, default=64)
    parser.add_argument("--rf-jobs", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-steps", type=int, default=100)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    validate_args(args)
    set_seed(args.seed)
    if args.mode == "calibrate":
        calibrate_saved_artifact(args)
        return
    if args.mode == "predict":
        write_submission(args.model_dir, args.data_dir, args.submission_out, args.eval_batch_size)
        return
    samples = load_jsonl(args.data_dir / "train.jsonl", limit=args.limit)
    label_map = load_labels(args.data_dir / "train_labels.csv")
    labels = action_labels(samples, label_map)
    groups = sample_groups(samples)
    if args.mode == "validate":
        splitter = GroupShuffleSplit(n_splits=1, test_size=args.valid_size, random_state=args.seed)
        train_rows, valid_rows = next(splitter.split(samples, labels, groups=groups))
    else:
        train_rows = np.arange(len(samples))
        valid_rows = np.empty(0, dtype=np.int64)
    train_samples = [samples[index] for index in train_rows]
    train_labels = labels[train_rows]
    train_groups = groups[train_rows]
    valid_samples = [samples[index] for index in valid_rows]
    valid_labels = labels[valid_rows] if len(valid_rows) else None
    print(
        f"mode={args.mode} train={len(train_samples):,} valid={len(valid_samples):,} "
        f"train_sessions={len(set(train_groups)):,}"
    )
    rf_oof, rf_valid, rf_artifact = fit_rf_expert(
        train_samples, train_labels, train_groups, valid_samples if valid_samples else None, args
    )
    model, tokenizer, feature_config = build_model_and_tokenizer(args, train_samples)
    train_dataset = TurnRFDataset(train_samples, train_labels, rf_oof, feature_config)
    collate = make_segment_collate(
        tokenizer,
        args.max_length,
        args.max_current_length,
        args.max_event_length,
        args.max_events,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate,
    )
    valid_loader = None
    if valid_samples and valid_labels is not None and rf_valid is not None:
        valid_loader = DataLoader(
            TurnRFDataset(valid_samples, valid_labels, rf_valid, feature_config),
            batch_size=args.eval_batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=torch.cuda.is_available(),
            collate_fn=collate,
        )
    print(
        f"max_length={args.max_length} current={args.max_current_length} "
        f"events={args.max_events} one_encoder_pass=true attention_dim={args.attention_dim}"
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_model(
        model,
        tokenizer,
        feature_config,
        rf_artifact,
        train_loader,
        valid_loader,
        train_labels,
        args,
        device,
    )


if __name__ == "__main__":
    main()
