"""Experiment 19: session-cross-fitted pair MLPs over cached fusion vectors.

Model 11 remains the base classifier.  When its top two actions belong to a
known confusion group, a small binary MLP sees the cached 940-dimensional
fusion vector and the 14 base probabilities.  A pair is accepted only when
out-of-fold predictions improve at least N of K disjoint session folds.

The cached encoder/head may have been trained on all rows, so absolute base
scores are still proxy scores.  Pair-MLP labels, however, are cross-fitted:
the MLP that predicts a row never trains on that row's session.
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
from safetensors.torch import load_file
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold
from torch import nn
from torch.utils.data import DataLoader

from mdeberta_06_multimodal import (
    ACTIONS,
    ACTION_TO_LABEL,
    ActionDataset,
    batch_to_device,
    load_artifact,
    load_jsonl,
    load_labels,
    make_collate,
    model_inputs,
    session_id,
    unpack_model_output,
)
from mdeberta_11_cached_reuse import FusionCapture, ids_digest, load_head


PAIR_GROUPS: dict[str, tuple[str, ...]] = {
    "inspect": ("read_file", "grep_search", "list_directory", "glob_pattern"),
    "modify": ("edit_file", "write_file", "apply_patch"),
    "execute": ("run_bash", "run_tests", "lint_or_typecheck"),
    "decide": ("ask_user", "plan_task", "web_search", "respond_only"),
}
EPSILON = 1e-7


class PairFusionMLP(nn.Module):
    """Two-branch binary classifier for one unordered action pair."""

    def __init__(
        self,
        fusion_dim: int,
        hidden_dim: int,
        probability_hidden_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.fusion_branch = nn.Sequential(
            nn.LayerNorm(fusion_dim),
            nn.Linear(fusion_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.probability_branch = nn.Sequential(
            nn.LayerNorm(len(ACTIONS)),
            nn.Linear(len(ACTIONS), probability_hidden_dim),
            nn.GELU(),
        )
        self.output = nn.Linear(hidden_dim + probability_hidden_dim, 1)

    def forward(
        self, fusion: torch.Tensor, log_probabilities: torch.Tensor
    ) -> torch.Tensor:
        hidden = torch.cat(
            (
                self.fusion_branch(fusion),
                self.probability_branch(log_probabilities),
            ),
            dim=-1,
        )
        return self.output(hidden).squeeze(-1)


def parse_grid(value: str) -> tuple[float, ...]:
    result = tuple(float(part.strip()) for part in value.split(",") if part.strip())
    if not result:
        raise ValueError("A gate grid cannot be empty")
    return result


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


def ordered_top_two(probabilities: np.ndarray) -> np.ndarray:
    unordered = np.argpartition(probabilities, -2, axis=1)[:, -2:]
    values = np.take_along_axis(probabilities, unordered, axis=1)
    order = np.argsort(values, axis=1)[:, ::-1]
    return np.take_along_axis(unordered, order, axis=1)


def pair_key(first: int, second: int) -> str:
    low, high = sorted((int(first), int(second)))
    return f"{ACTIONS[low]}|{ACTIONS[high]}"


def pair_indices(key: str) -> tuple[int, int]:
    first, second = key.split("|", maxsplit=1)
    return ACTION_TO_LABEL[first], ACTION_TO_LABEL[second]


def pair_group(first: int, second: int) -> str | None:
    left, right = ACTIONS[first], ACTIONS[second]
    for name, members in PAIR_GROUPS.items():
        if left in members and right in members:
            return name
    return None


def validate_cache(
    samples: list[dict[str, Any]], cache_path: Path, allow_prefix: bool
) -> None:
    metadata_path = cache_path.with_suffix(".json")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Missing cache metadata: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    cache_rows = int(metadata.get("rows", -1))
    if cache_rows < len(samples):
        raise ValueError("Fusion cache is shorter than the requested dataset")
    if cache_rows == len(samples):
        if metadata.get("ids_sha256") != ids_digest(samples):
            raise ValueError("Fusion cache row order does not match train.jsonl")
    elif not allow_prefix:
        raise ValueError("Fusion cache has extra rows; expected the full matching data")
    else:
        print("WARNING: limit mode cannot verify the cache prefix digest")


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


@torch.no_grad()
def cached_views(
    samples: list[dict[str, Any]],
    cache_path: Path,
    head_dir: Path,
    batch_size: int,
    correction_override: float | None,
    allow_prefix: bool,
) -> tuple[torch.Tensor, np.ndarray]:
    validate_cache(samples, cache_path, allow_prefix)
    cached = load_file(cache_path, device="cpu")
    rows = len(samples)
    fusion = cached["fusion"][:rows].contiguous()
    base_logits = cached["base_logits"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    head, config = load_head(head_dir, device)
    correction = (
        float(config.get("correction_weight", 1.0))
        if correction_override is None
        else correction_override
    )
    bias = torch.tensor(
        config.get("class_bias", [0.0] * len(ACTIONS)),
        dtype=torch.float32,
        device=device,
    )
    probability_rows: list[np.ndarray] = []
    for start in range(0, rows, batch_size):
        stop = min(rows, start + batch_size)
        fusion_batch = fusion[start:stop].to(device=device, dtype=torch.float32)
        base_batch = base_logits[start:stop].to(device=device, dtype=torch.float32)
        output = head(fusion_batch, base_batch)
        corrected = base_batch + correction * (output["logits"] - base_batch)
        probability_rows.append(
            torch.softmax(corrected + bias, dim=-1).cpu().numpy()
        )
    probabilities = np.concatenate(probability_rows).astype(np.float32)
    print(
        f"cached_views rows={rows:,} fusion_dim={fusion.shape[1]} "
        f"device={device} correction_weight={correction:.3f}"
    )
    return fusion, probabilities


@torch.no_grad()
def predict_views(
    samples: list[dict[str, Any]],
    base_model_dir: Path,
    head_dir: Path,
    batch_size: int,
    correction_override: float | None,
) -> tuple[torch.Tensor, np.ndarray]:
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
    probability_rows: list[np.ndarray] = []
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
                raise RuntimeError("Failed to capture model-11 fusion vectors")
            fusion = capture.value.float()
            output = head(fusion, base_logits.float())
            corrected = base_logits.float() + correction * (
                output["logits"] - base_logits.float()
            )
            fusion_rows.append(fusion.detach().to(device="cpu", dtype=torch.float16))
            probability_rows.append(
                torch.softmax(corrected + bias, dim=-1).cpu().numpy()
            )
    finally:
        handle.remove()
    return (
        torch.cat(fusion_rows).contiguous(),
        np.concatenate(probability_rows).astype(np.float32),
    )


def make_model(fusion_dim: int, args: argparse.Namespace) -> PairFusionMLP:
    return PairFusionMLP(
        fusion_dim,
        args.hidden_dim,
        args.probability_hidden_dim,
        args.dropout,
    )


def train_pair_model(
    fusion: torch.Tensor,
    base_probabilities: np.ndarray,
    labels: np.ndarray,
    indices: np.ndarray,
    first: int,
    args: argparse.Namespace,
    seed: int,
) -> tuple[PairFusionMLP, float]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    x_fusion = fusion[torch.as_tensor(indices, dtype=torch.long)].to(
        device=device, dtype=torch.float32
    )
    x_probabilities = torch.from_numpy(
        np.log(np.clip(base_probabilities[indices], EPSILON, 1.0))
    ).to(device=device, dtype=torch.float32)
    targets = torch.from_numpy((labels[indices] == first).astype(np.float32)).to(device)
    positives = float(targets.sum().item())
    negatives = float(len(targets) - positives)
    if positives == 0 or negatives == 0:
        raise ValueError("A pair model requires both classes")
    positive_weight = negatives / positives
    model = make_model(int(fusion.shape[1]), args).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(positive_weight, device=device)
    )
    last_loss = math.nan
    for _epoch in range(args.epochs):
        model.train()
        permutation = torch.randperm(len(targets), device=device)
        total_loss = 0.0
        batches = 0
        for start in range(0, len(targets), args.batch_size):
            selected = permutation[start : start + args.batch_size]
            optimizer.zero_grad(set_to_none=True)
            logits = model(x_fusion[selected], x_probabilities[selected])
            loss = criterion(logits, targets[selected])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            total_loss += float(loss.detach())
            batches += 1
        last_loss = total_loss / max(1, batches)
    model.eval()
    del x_fusion, x_probabilities, targets
    return model, last_loss


@torch.no_grad()
def predict_pair_first(
    model: PairFusionMLP,
    fusion: torch.Tensor,
    base_probabilities: np.ndarray,
    indices: np.ndarray,
    batch_size: int,
) -> np.ndarray:
    device = next(model.parameters()).device
    rows: list[np.ndarray] = []
    for start in range(0, len(indices), batch_size):
        selected = indices[start : start + batch_size]
        fusion_batch = fusion[torch.as_tensor(selected, dtype=torch.long)].to(
            device=device, dtype=torch.float32
        )
        probability_batch = torch.from_numpy(
            np.log(np.clip(base_probabilities[selected], EPSILON, 1.0))
        ).to(device=device, dtype=torch.float32)
        rows.append(torch.sigmoid(model(fusion_batch, probability_batch)).cpu().numpy())
    return np.concatenate(rows).astype(np.float32) if rows else np.empty(0, np.float32)


def export_model(model: PairFusionMLP) -> dict[str, torch.Tensor]:
    return {
        name: tensor.detach().to(device="cpu", dtype=torch.float16).contiguous()
        for name, tensor in model.state_dict().items()
    }


def restore_model(
    state: dict[str, torch.Tensor], fusion_dim: int, settings: dict[str, Any]
) -> PairFusionMLP:
    model = PairFusionMLP(
        fusion_dim,
        int(settings["hidden_dim"]),
        int(settings["probability_hidden_dim"]),
        float(settings["dropout"]),
    )
    model.load_state_dict(
        {name: tensor.float() for name, tensor in state.items()}, strict=True
    )
    return model


def candidate_pairs(
    top_two: np.ndarray,
    protected_actions: tuple[str, ...],
    min_route_support: int,
) -> dict[str, int]:
    protected = set(protected_actions)
    counts: dict[str, int] = {}
    for first, second in top_two:
        first, second = int(first), int(second)
        if pair_group(first, second) is None:
            continue
        if ACTIONS[first] in protected or ACTIONS[second] in protected:
            continue
        key = pair_key(first, second)
        counts[key] = counts.get(key, 0) + 1
    return {
        key: count
        for key, count in sorted(counts.items(), key=lambda item: -item[1])
        if count >= min_route_support
    }


def fold_assignments(
    labels: np.ndarray, groups: np.ndarray, folds: int, seed: int
) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
    splitter = GroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    assignments = np.full(len(labels), -1, dtype=np.int16)
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for fold, (train_indices, valid_indices) in enumerate(
        splitter.split(labels, labels, groups=groups)
    ):
        assignments[valid_indices] = fold
        splits.append((train_indices, valid_indices))
    if (assignments < 0).any():
        raise RuntimeError("OOF fold assignment is incomplete")
    return assignments, splits


def build_oof_pair_probabilities(
    fusion: torch.Tensor,
    base_probabilities: np.ndarray,
    labels: np.ndarray,
    top_two: np.ndarray,
    pairs: dict[str, int],
    splits: list[tuple[np.ndarray, np.ndarray]],
    args: argparse.Namespace,
) -> tuple[
    dict[str, np.ndarray],
    dict[str, list[dict[str, torch.Tensor]]],
]:
    outputs = {
        key: np.full(len(labels), np.nan, dtype=np.float32) for key in pairs
    }
    fold_models: dict[str, list[dict[str, torch.Tensor]]] = {
        key: [] for key in pairs
    }
    started = time.monotonic()
    model_count = 0
    for fold, (train_indices, valid_indices) in enumerate(splits):
        for pair_offset, key in enumerate(pairs):
            first, second = pair_indices(key)
            pair_train = train_indices[
                (labels[train_indices] == first) | (labels[train_indices] == second)
            ]
            route_valid = valid_indices[
                (np.minimum(top_two[valid_indices, 0], top_two[valid_indices, 1]) == min(first, second))
                & (np.maximum(top_two[valid_indices, 0], top_two[valid_indices, 1]) == max(first, second))
            ]
            if len(route_valid) == 0:
                continue
            model, loss = train_pair_model(
                fusion,
                base_probabilities,
                labels,
                pair_train,
                first,
                args,
                args.seed + fold * 1000 + pair_offset,
            )
            outputs[key][route_valid] = predict_pair_first(
                model,
                fusion,
                base_probabilities,
                route_valid,
                args.pair_batch_size,
            )
            fold_models[key].append(export_model(model))
            model_count += 1
            print(
                f"oof_fold={fold+1}/{len(splits)} pair={key} "
                f"train={len(pair_train):,} route_valid={len(route_valid):,} "
                f"loss={loss:.5f} elapsed_min={(time.monotonic()-started)/60:.1f}"
            )
            del model
    print(f"oof_models_trained={model_count} elapsed_min={(time.monotonic()-started)/60:.1f}")
    return outputs, fold_models


def pair_proposal(
    base_probabilities: np.ndarray,
    pair_probability: np.ndarray,
    first: int,
    second: int,
    config: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    first_base = np.clip(base_probabilities[:, first], EPSILON, 1.0)
    second_base = np.clip(base_probabilities[:, second], EPSILON, 1.0)
    first_expert = np.clip(pair_probability, EPSILON, 1.0 - EPSILON)
    combined = np.log(first_base / second_base) + float(config["alpha"]) * np.log(
        first_expert / (1.0 - first_expert)
    )
    proposed = np.where(combined >= 0.0, first, second).astype(np.int64)
    eligible = (
        np.isfinite(pair_probability)
        & (np.abs(first_expert - 0.5) >= float(config["min_expert_margin"]))
        & (np.abs(first_base - second_base) <= float(config["max_base_margin"]))
    )
    return proposed, eligible


def tune_stable_gates(
    labels: np.ndarray,
    base_probabilities: np.ndarray,
    fold_ids: np.ndarray,
    oof_probabilities: dict[str, np.ndarray],
    args: argparse.Namespace,
) -> dict[str, dict[str, Any]]:
    base_predictions = base_probabilities.argmax(axis=1).astype(np.int64)
    base_score = fixed_macro_f1(labels, base_predictions)
    gates: dict[str, dict[str, Any]] = {}
    for key, pair_probability in oof_probabilities.items():
        first, second = pair_indices(key)
        best: tuple[float, float, dict[str, Any]] | None = None
        for alpha in args.alpha_grid:
            for expert_margin in args.expert_margin_grid:
                for base_margin in args.base_margin_grid:
                    config = {
                        "alpha": float(alpha),
                        "min_expert_margin": float(expert_margin),
                        "max_base_margin": float(base_margin),
                    }
                    proposed, eligible = pair_proposal(
                        base_probabilities,
                        pair_probability,
                        first,
                        second,
                        config,
                    )
                    change = eligible & (proposed != base_predictions)
                    overrides = int(change.sum())
                    if overrides < args.min_overrides:
                        continue
                    candidate = base_predictions.copy()
                    candidate[change] = proposed[change]
                    fixed = int(((base_predictions != labels) & (candidate == labels)).sum())
                    broken = int(((base_predictions == labels) & (candidate != labels)).sum())
                    if fixed - broken < args.min_net_gain:
                        continue
                    fold_deltas: list[float] = []
                    for fold in range(args.folds):
                        fold_rows = fold_ids == fold
                        fold_deltas.append(
                            fixed_macro_f1(labels[fold_rows], candidate[fold_rows])
                            - fixed_macro_f1(labels[fold_rows], base_predictions[fold_rows])
                        )
                    positive_folds = sum(delta > 0.0 for delta in fold_deltas)
                    if positive_folds < args.required_positive_folds:
                        continue
                    score = fixed_macro_f1(labels, candidate)
                    gain = score - base_score
                    median_delta = float(np.median(fold_deltas))
                    enriched = {
                        **config,
                        "oof_support": int(np.isfinite(pair_probability).sum()),
                        "oof_overrides": overrides,
                        "oof_fixed": fixed,
                        "oof_broken": broken,
                        "oof_macro_gain": gain,
                        "positive_folds": positive_folds,
                        "fold_deltas": fold_deltas,
                    }
                    if best is None or (gain, median_delta) > (best[0], best[1]):
                        best = gain, median_delta, enriched
        if best is None or best[0] < args.min_pair_oof_gain:
            print(f"pair_rejected={key} reason=no_stable_gain")
            continue
        gates[key] = best[2]
        config = best[2]
        print(
            f"pair_accepted={key} gain={config['oof_macro_gain']:+.6f} "
            f"positive_folds={config['positive_folds']}/{args.folds} "
            f"overrides={config['oof_overrides']} fixed={config['oof_fixed']} "
            f"broken={config['oof_broken']} alpha={config['alpha']:.2f} "
            f"expert_margin={config['min_expert_margin']:.2f} "
            f"base_margin={config['max_base_margin']:.2f}"
        )
    return gates


def apply_oof_gates(
    base_probabilities: np.ndarray,
    oof_probabilities: dict[str, np.ndarray],
    gates: dict[str, dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    predictions = base_probabilities.argmax(axis=1).astype(np.int64)
    overridden = np.zeros(len(predictions), dtype=bool)
    counts: dict[str, int] = {}
    for key, config in gates.items():
        first, second = pair_indices(key)
        proposed, eligible = pair_proposal(
            base_probabilities,
            oof_probabilities[key],
            first,
            second,
            config,
        )
        change = eligible & (proposed != predictions)
        predictions[change] = proposed[change]
        overridden |= change
        counts[key] = int(change.sum())
    return predictions, overridden, counts


def evaluation_summary(
    labels: np.ndarray,
    base_probabilities: np.ndarray,
    predictions: np.ndarray,
    overridden: np.ndarray,
    fold_ids: np.ndarray | None = None,
) -> dict[str, Any]:
    base_predictions = base_probabilities.argmax(axis=1).astype(np.int64)
    top_two = ordered_top_two(base_probabilities)
    in_top_two = (top_two[:, 0] == labels) | (top_two[:, 1] == labels)
    oracle = base_predictions.copy()
    oracle[in_top_two] = labels[in_top_two]
    base_per_class = f1_score(
        labels,
        base_predictions,
        labels=np.arange(len(ACTIONS)),
        average=None,
        zero_division=0,
    )
    reranked_per_class = f1_score(
        labels,
        predictions,
        labels=np.arange(len(ACTIONS)),
        average=None,
        zero_division=0,
    )
    base_macro = fixed_macro_f1(labels, base_predictions)
    reranked_macro = fixed_macro_f1(labels, predictions)
    summary: dict[str, Any] = {
        "rows": len(labels),
        "base_macro_f1": base_macro,
        "reranked_macro_f1": reranked_macro,
        "delta_macro_f1": reranked_macro - base_macro,
        "base_accuracy": float(accuracy_score(labels, base_predictions)),
        "reranked_accuracy": float(accuracy_score(labels, predictions)),
        "top2_coverage": float(in_top_two.mean()),
        "top2_oracle_macro_f1": fixed_macro_f1(labels, oracle),
        "overrides": int(overridden.sum()),
        "fixed": int(((base_predictions != labels) & (predictions == labels)).sum()),
        "broken": int(((base_predictions == labels) & (predictions != labels)).sum()),
        "per_class": {
            action: {
                "base_f1": float(base),
                "reranked_f1": float(reranked),
                "delta": float(reranked - base),
            }
            for action, base, reranked in zip(
                ACTIONS, base_per_class, reranked_per_class, strict=True
            )
        },
    }
    if fold_ids is not None:
        fold_deltas = []
        for fold in sorted(set(int(value) for value in fold_ids)):
            rows = fold_ids == fold
            fold_deltas.append(
                fixed_macro_f1(labels[rows], predictions[rows])
                - fixed_macro_f1(labels[rows], base_predictions[rows])
            )
        summary["fold_deltas"] = fold_deltas
        summary["positive_folds"] = sum(delta > 0 for delta in fold_deltas)
    return summary


def print_summary(name: str, summary: dict[str, Any]) -> None:
    print(
        f"split={name} rows={summary['rows']:,} "
        f"base_macro_f1={summary['base_macro_f1']:.6f} "
        f"reranked_macro_f1={summary['reranked_macro_f1']:.6f} "
        f"delta={summary['delta_macro_f1']:+.6f} "
        f"top2_coverage={summary['top2_coverage']:.4f} "
        f"top2_oracle_macro_f1={summary['top2_oracle_macro_f1']:.6f} "
        f"overrides={summary['overrides']} fixed={summary['fixed']} "
        f"broken={summary['broken']}"
    )
    if "fold_deltas" in summary:
        print(
            f"fold_deltas={[round(value, 6) for value in summary['fold_deltas']]} "
            f"positive_folds={summary['positive_folds']}/{len(summary['fold_deltas'])}"
        )
    print(f"{name}_per_class_f1:")
    for action in ACTIONS:
        row = summary["per_class"][action]
        print(
            f"  {action:18s} base={row['base_f1']:.6f} "
            f"reranked={row['reranked_f1']:.6f} delta={row['delta']:+.6f}"
        )


def settings_from_args(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "folds": args.folds,
        "required_positive_folds": args.required_positive_folds,
        "hidden_dim": args.hidden_dim,
        "probability_hidden_dim": args.probability_hidden_dim,
        "dropout": args.dropout,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "max_grad_norm": args.max_grad_norm,
        "protected_actions": list(args.protected_actions),
        "correction_weight_override": args.correction_weight,
        "seed": args.seed,
        "min_oof_gain": args.min_oof_gain,
    }


def save_artifact(path: Path, artifact: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, path, compress=3)
    print(f"artifact_saved={path} size_mb={path.stat().st_size/(1024*1024):.1f}")


def validate(args: argparse.Namespace) -> None:
    started = time.monotonic()
    samples, labels, groups = load_training_rows(args.data_dir, args.limit)
    fusion, base_probabilities = cached_views(
        samples,
        args.cache_path,
        args.head_dir,
        args.head_batch_size,
        args.correction_weight,
        args.limit is not None,
    )
    top_two = ordered_top_two(base_probabilities)
    pairs = candidate_pairs(
        top_two, args.protected_actions, args.min_route_support
    )
    print(
        f"candidate_pairs={json.dumps(pairs, ensure_ascii=False)} "
        f"protected={list(args.protected_actions)}"
    )
    if not pairs:
        raise RuntimeError("No confusion pair meets the route-support threshold")
    fold_ids, splits = fold_assignments(labels, groups, args.folds, args.seed)
    oof_probabilities, fold_models = build_oof_pair_probabilities(
        fusion,
        base_probabilities,
        labels,
        top_two,
        pairs,
        splits,
        args,
    )
    gates = tune_stable_gates(
        labels, base_probabilities, fold_ids, oof_probabilities, args
    )
    predictions, overridden, counts = apply_oof_gates(
        base_probabilities, oof_probabilities, gates
    )
    summary = evaluation_summary(
        labels, base_probabilities, predictions, overridden, fold_ids
    )
    approved = bool(
        gates
        and summary["delta_macro_f1"] >= args.min_oof_gain
        and summary.get("positive_folds", 0) >= args.required_positive_folds
        and summary["fixed"] > summary["broken"]
    )
    print(
        "WARNING: the base fusion/head may be train-full. Absolute scores are "
        "proxy scores; pair-MLP predictions are session-group OOF."
    )
    print_summary("session_oof", summary)
    print(f"pair_override_counts={json.dumps(counts, ensure_ascii=False)}")
    print(
        f"quality_gate={'PASS' if approved else 'FAIL'} "
        f"required_delta={args.min_oof_gain:.6f} stable_pairs={len(gates)}"
    )
    artifact = {
        "schema_version": 2,
        "experiment": "19_fusion_pair_mlp_stability",
        "actions": ACTIONS,
        "pair_groups": PAIR_GROUPS,
        "fusion_dim": int(fusion.shape[1]),
        "candidate_pairs": pairs,
        "pair_gates": gates,
        "models": {key: fold_models[key] for key in gates},
        "approved": approved,
        "trained_on_full": False,
        "proxy_base": True,
        "settings": settings_from_args(args),
        "oof": summary,
        "pair_override_counts": counts,
    }
    save_artifact(args.validation_out, artifact)
    metrics_path = args.validation_out.with_suffix(".metrics.json")
    metrics_artifact = {**artifact, "models": "stored_in_joblib_artifact"}
    metrics_path.write_text(
        json.dumps(metrics_artifact, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    print(f"elapsed_min={(time.monotonic()-started)/60:.1f}")


def verify_training_settings(
    artifact: dict[str, Any], args: argparse.Namespace
) -> None:
    current = settings_from_args(args)
    validated = artifact.get("settings", {})
    keys = (
        "hidden_dim",
        "probability_hidden_dim",
        "dropout",
        "epochs",
        "batch_size",
        "learning_rate",
        "weight_decay",
        "max_grad_norm",
        "protected_actions",
        "correction_weight_override",
        "seed",
    )
    mismatched = {
        key: {"validated": validated.get(key), "requested": current.get(key)}
        for key in keys
        if validated.get(key) != current.get(key)
    }
    if mismatched:
        raise ValueError(
            "Pair-MLP settings changed after validation: "
            + json.dumps(mismatched, ensure_ascii=False, sort_keys=True)
        )


def train_full(args: argparse.Namespace) -> None:
    started = time.monotonic()
    validation_artifact = joblib.load(args.validation_out)
    if int(validation_artifact.get("schema_version", 0)) != 2:
        raise ValueError("Run experiment-19 validation again with the current code")
    if tuple(validation_artifact.get("actions", ())) != ACTIONS:
        raise ValueError("Validation artifact action order mismatch")
    if not validation_artifact.get("approved", False) and not args.allow_unapproved:
        raise RuntimeError(
            "Experiment 19 did not pass its OOF quality gate. "
            "ALLOW_UNAPPROVED_19=1 is diagnostic only."
        )
    verify_training_settings(validation_artifact, args)
    models = validation_artifact.get("models", {})
    for key in validation_artifact["pair_gates"]:
        members = models.get(key, [])
        if len(members) < args.required_positive_folds:
            raise ValueError(
                f"Pair {key} has only {len(members)} cross-fit ensemble members"
            )
        print(f"crossfit_ensemble_pair={key} members={len(members)}")
    artifact = {
        **validation_artifact,
        "models": models,
        "trained_on_full": args.limit is None,
        "training_strategy": "session_crossfit_ensemble",
        "full_rows": int(validation_artifact.get("oof", {}).get("rows", 0)),
    }
    save_artifact(args.model_out, artifact)
    print(f"elapsed_min={(time.monotonic()-started)/60:.1f}")


def apply_full_models(
    fusion: torch.Tensor,
    base_probabilities: np.ndarray,
    artifact: dict[str, Any],
    inference_batch_size: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    predictions = base_probabilities.argmax(axis=1).astype(np.int64)
    top_two = ordered_top_two(base_probabilities)
    overridden = np.zeros(len(predictions), dtype=bool)
    counts: dict[str, int] = {}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for key, config in artifact["pair_gates"].items():
        first, second = pair_indices(key)
        route = np.flatnonzero(
            (np.minimum(top_two[:, 0], top_two[:, 1]) == min(first, second))
            & (np.maximum(top_two[:, 0], top_two[:, 1]) == max(first, second))
        )
        if len(route) == 0:
            counts[key] = 0
            continue
        member_probabilities: list[np.ndarray] = []
        states = artifact["models"].get(key, [])
        if not states:
            raise ValueError(f"Missing cross-fit models for pair: {key}")
        for state in states:
            model = restore_model(
                state, int(artifact["fusion_dim"]), artifact["settings"]
            ).to(device).eval()
            member_probabilities.append(
                predict_pair_first(
                    model, fusion, base_probabilities, route, inference_batch_size
                )
            )
            del model
        pair_probability = np.mean(member_probabilities, axis=0, dtype=np.float32)
        proposed, eligible = pair_proposal(
            base_probabilities[route],
            pair_probability,
            first,
            second,
            config,
        )
        change_local = eligible & (proposed != predictions[route])
        changed_rows = route[change_local]
        predictions[changed_rows] = proposed[change_local]
        overridden[changed_rows] = True
        counts[key] = int(len(changed_rows))
    return predictions, {
        "rows": len(predictions),
        "overrides": int(overridden.sum()),
        "override_rate": float(overridden.mean()) if len(overridden) else 0.0,
        "pair_counts": counts,
    }


def write_submission(args: argparse.Namespace) -> None:
    artifact = joblib.load(args.model_out)
    if not artifact.get("trained_on_full", False):
        raise ValueError("Prediction requires a train-full experiment-19 artifact")
    verify_training_settings(artifact, args)
    samples = load_jsonl(args.data_dir / "test.jsonl")
    fusion, base_probabilities = predict_views(
        samples,
        args.base_model_dir,
        args.head_dir,
        args.transformer_batch_size,
        args.correction_weight,
    )
    predictions, stats = apply_full_models(
        fusion, base_probabilities, artifact, args.pair_batch_size
    )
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
    print(
        f"submission_saved={args.submission_out} rows={len(rows):,} "
        f"overrides={stats['overrides']} override_rate={stats['override_rate']:.4f}"
    )
    print(f"pair_counts={json.dumps(stats['pair_counts'], ensure_ascii=False)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("validate", "train-full", "predict"))
    parser.add_argument("--data-dir", type=Path, default=Path("./data"))
    parser.add_argument(
        "--cache-path", type=Path, default=Path("./artifacts/fusion_cache_08.safetensors")
    )
    parser.add_argument(
        "--head-dir", type=Path, default=Path("./artifacts/mdeberta_11_cached_reuse")
    )
    parser.add_argument(
        "--base-model-dir", type=Path, default=Path("./artifacts/mdeberta_08_recency")
    )
    parser.add_argument(
        "--validation-out", type=Path, default=Path("./artifacts/fusion_reranker_19_validation.joblib")
    )
    parser.add_argument(
        "--model-out", type=Path, default=Path("./artifacts/fusion_reranker_19_full.joblib")
    )
    parser.add_argument(
        "--submission-out", type=Path, default=Path("./output/fusion_reranker_19_submission.csv")
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--required-positive-folds", type=int, default=4)
    parser.add_argument("--hidden-dim", type=int, default=48)
    parser.add_argument("--probability-hidden-dim", type=int, default=16)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--transformer-batch-size", type=int, default=8)
    parser.add_argument("--pair-batch-size", type=int, default=4096)
    parser.add_argument("--head-batch-size", type=int, default=4096)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--correction-weight", type=float, default=None)
    parser.add_argument("--min-route-support", type=int, default=500)
    parser.add_argument("--min-overrides", type=int, default=50)
    parser.add_argument("--min-net-gain", type=int, default=5)
    parser.add_argument("--min-pair-oof-gain", type=float, default=2e-4)
    parser.add_argument("--min-oof-gain", type=float, default=0.005)
    parser.add_argument("--alpha-grid", default="0.5,1.0,1.5")
    parser.add_argument("--expert-margin-grid", default="0.05,0.10,0.20")
    parser.add_argument("--base-margin-grid", default="0.05,0.10,0.20,0.40")
    parser.add_argument(
        "--protected-actions", default="edit_file,write_file,respond_only"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--allow-unapproved", action="store_true")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    args.alpha_grid = parse_grid(args.alpha_grid)
    args.expert_margin_grid = parse_grid(args.expert_margin_grid)
    args.base_margin_grid = parse_grid(args.base_margin_grid)
    args.protected_actions = tuple(
        value.strip() for value in args.protected_actions.split(",") if value.strip()
    )
    unknown = sorted(set(args.protected_actions) - set(ACTIONS))
    if unknown:
        raise ValueError(f"Unknown protected actions: {unknown}")
    if args.folds < 2:
        raise ValueError("--folds must be at least 2")
    if not 1 <= args.required_positive_folds <= args.folds:
        raise ValueError("--required-positive-folds must be between 1 and folds")
    if args.hidden_dim < 1 or args.probability_hidden_dim < 1:
        raise ValueError("MLP hidden dimensions must be positive")
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("Epochs and batch size must be positive")


def main() -> None:
    args = parse_args()
    validate_args(args)
    if args.mode == "validate":
        validate(args)
    elif args.mode == "train-full":
        train_full(args)
    else:
        write_submission(args)


if __name__ == "__main__":
    main()
