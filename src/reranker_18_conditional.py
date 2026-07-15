"""Experiment 18: conditional confusion-pair reranker over model 11.

The expensive Transformer is not retrained.  Model-11 probabilities decide
which two labels are plausible, and four lightweight sparse experts only
rerank known confusion pairs.  A learned gate is allowed to abstain, so rows
outside validated confusion regions keep the original model-11 prediction.

Validation deliberately separates session groups into expert-train,
gate-calibration, and untouched gate-audit partitions.  The cached model-11
artifact may itself have been fitted on all rows; therefore the report calls
the final partition a *proxy audit* and never presents its absolute score as
an honest out-of-fold Transformer score.  The reranker delta is still useful
as a conservative, low-cost quality gate before leaderboard submission.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import torch
from safetensors.torch import load_file
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit

from lr_05_context_tfidf import transform_feature_stack
from mdeberta_06_multimodal import (
    ACTIONS,
    ACTION_TO_LABEL,
    load_jsonl,
    load_labels,
    session_id,
)
from mdeberta_11_cached_reuse import ids_digest, load_head, predict_probabilities


EXPERT_GROUPS: dict[str, tuple[str, ...]] = {
    "inspect": ("read_file", "grep_search", "list_directory", "glob_pattern"),
    "modify": ("edit_file", "write_file", "apply_patch"),
    "execute": ("run_bash", "run_tests", "lint_or_typecheck"),
    "decide": ("ask_user", "plan_task", "web_search", "respond_only"),
}
EPSILON = 1e-7


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_grid(value: str, converter: Any = float) -> tuple[Any, ...]:
    result = tuple(
        converter(part.strip()) for part in value.split(",") if part.strip()
    )
    if not result:
        raise ValueError("A search grid cannot be empty")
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
    if probabilities.ndim != 2 or probabilities.shape[1] != len(ACTIONS):
        raise ValueError(f"Expected [rows,{len(ACTIONS)}] probabilities")
    unordered = np.argpartition(probabilities, -2, axis=1)[:, -2:]
    values = np.take_along_axis(probabilities, unordered, axis=1)
    order = np.argsort(values, axis=1)[:, ::-1]
    return np.take_along_axis(unordered, order, axis=1)


def pair_key(first: int, second: int) -> str:
    low, high = sorted((int(first), int(second)))
    return f"{ACTIONS[low]}|{ACTIONS[high]}"


def pair_indices(key: str) -> tuple[int, int]:
    left, right = key.split("|", maxsplit=1)
    return ACTION_TO_LABEL[left], ACTION_TO_LABEL[right]


def group_for_pair(first: int, second: int) -> str | None:
    first_name, second_name = ACTIONS[first], ACTIONS[second]
    for name, members in EXPERT_GROUPS.items():
        if first_name in members and second_name in members:
            return name
    return None


def validate_cache_alignment(
    samples: list[dict[str, Any]], cache_path: Path, allow_prefix: bool
) -> None:
    metadata_path = cache_path.with_suffix(".json")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Missing fusion cache metadata: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    cache_rows = int(metadata.get("rows", -1))
    if cache_rows < len(samples):
        raise ValueError(
            f"Fusion cache has {cache_rows:,} rows but {len(samples):,} are required"
        )
    if cache_rows == len(samples):
        if metadata.get("ids_sha256") != ids_digest(samples):
            raise ValueError("Fusion cache row order does not match train.jsonl")
    elif not allow_prefix:
        raise ValueError("Fusion cache has extra rows; use matching full data")
    else:
        print(
            "WARNING: limit mode verifies cache length but cannot verify the "
            "prefix digest"
        )


@torch.no_grad()
def cached_model11_probabilities(
    cache_path: Path,
    head_dir: Path,
    rows: int,
    batch_size: int,
    correction_override: float | None,
) -> np.ndarray:
    cached = load_file(cache_path, device="cpu")
    if len(cached["fusion"]) < rows:
        raise ValueError("Fusion cache is shorter than the requested data")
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
    output_rows: list[np.ndarray] = []
    for start in range(0, rows, batch_size):
        stop = min(rows, start + batch_size)
        fusion = cached["fusion"][start:stop].to(device=device, dtype=torch.float32)
        base = cached["base_logits"][start:stop].to(
            device=device, dtype=torch.float32
        )
        output = head(fusion, base)
        corrected = base + correction * (output["logits"] - base)
        output_rows.append(torch.softmax(corrected + bias, dim=-1).cpu().numpy())
    probabilities = np.concatenate(output_rows)
    print(
        f"cached_model11_probabilities rows={len(probabilities):,} "
        f"device={device} correction_weight={correction:.3f}"
    )
    return probabilities


def load_training_rows(
    data_dir: Path, limit: int | None
) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray]:
    samples = load_jsonl(data_dir / "train.jsonl", limit=limit)
    label_map = load_labels(data_dir / "train_labels.csv")
    ids = [str(sample.get("id", "")) for sample in samples]
    if len(ids) != len(set(ids)) or any(not sample_id for sample_id in ids):
        raise ValueError("Training ids must be unique and non-empty")
    labels = np.asarray(
        [ACTION_TO_LABEL[label_map[sample_id]] for sample_id in ids], dtype=np.int64
    )
    groups = np.asarray([session_id(sample_id) for sample_id in ids])
    return samples, labels, groups


def transform_features(
    samples: list[dict[str, Any]], feature_artifact: dict[str, Any]
) -> sparse.csr_matrix:
    if "feature_stack" not in feature_artifact:
        raise ValueError("LR artifact does not contain feature_stack")
    matrix = transform_feature_stack(samples, feature_artifact["feature_stack"])
    return matrix.astype(np.float32).tocsr()


def fit_group_experts(
    features: sparse.csr_matrix,
    labels: np.ndarray,
    train_indices: np.ndarray,
    args: argparse.Namespace,
) -> dict[str, LogisticRegression]:
    experts: dict[str, LogisticRegression] = {}
    for offset, (group_name, action_names) in enumerate(EXPERT_GROUPS.items()):
        usable_actions = [
            name for name in action_names if name not in set(args.protected_actions)
        ]
        if len(usable_actions) < 2:
            print(
                f"expert={group_name} skipped=protected_actions "
                f"usable={usable_actions}"
            )
            continue
        group_labels = np.asarray([ACTION_TO_LABEL[name] for name in action_names])
        selected = train_indices[np.isin(labels[train_indices], group_labels)]
        present = np.unique(labels[selected])
        if set(present.tolist()) != set(group_labels.tolist()):
            raise ValueError(f"Missing a class while fitting {group_name}: {present}")
        classifier = LogisticRegression(
            C=args.expert_c,
            class_weight="balanced",
            solver=args.solver,
            max_iter=args.max_iter,
            tol=args.tol,
            random_state=args.seed + offset,
        )
        started = time.monotonic()
        classifier.fit(features[selected], labels[selected])
        classifier.coef_ = classifier.coef_.astype(np.float32)
        classifier.intercept_ = classifier.intercept_.astype(np.float32)
        experts[group_name] = classifier
        print(
            f"expert={group_name} rows={len(selected):,} "
            f"classes={[ACTIONS[int(i)] for i in classifier.classes_]} "
            f"iterations={np.asarray(classifier.n_iter_).tolist()} "
            f"elapsed_min={(time.monotonic()-started)/60:.2f}"
        )
    return experts


def expert_probability_matrix(
    features: sparse.csr_matrix,
    experts: dict[str, LogisticRegression],
) -> np.ndarray:
    result = np.zeros((features.shape[0], len(ACTIONS)), dtype=np.float32)
    for group_name, classifier in experts.items():
        probabilities = classifier.predict_proba(features).astype(np.float32)
        for column, label in enumerate(classifier.classes_):
            result[:, int(label)] = probabilities[:, column]
        expected = {ACTION_TO_LABEL[name] for name in EXPERT_GROUPS[group_name]}
        if set(int(value) for value in classifier.classes_) != expected:
            raise ValueError(f"Expert class mismatch for {group_name}")
    return result


def proposal_for_pair(
    base_probabilities: np.ndarray,
    expert_probabilities: np.ndarray,
    first: int,
    second: int,
    config: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    base_first = np.clip(base_probabilities[:, first], EPSILON, 1.0)
    base_second = np.clip(base_probabilities[:, second], EPSILON, 1.0)
    expert_first = np.clip(expert_probabilities[:, first], EPSILON, 1.0)
    expert_second = np.clip(expert_probabilities[:, second], EPSILON, 1.0)
    expert_pair_first = expert_first / (expert_first + expert_second)
    combined_log_odds = np.log(base_first / base_second) + float(
        config["alpha"]
    ) * np.log(expert_first / expert_second)
    proposed = np.where(combined_log_odds >= 0.0, first, second)
    expert_margin = np.abs(expert_pair_first - 0.5)
    base_margin = np.abs(base_first - base_second)
    eligible = (
        (expert_margin >= float(config["min_expert_margin"]))
        & (base_margin <= float(config["max_base_margin"]))
    )
    return proposed.astype(np.int64), eligible


def apply_pair_gates(
    base_probabilities: np.ndarray,
    expert_probabilities: np.ndarray,
    pair_gates: dict[str, dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    predictions = base_probabilities.argmax(axis=1).astype(np.int64)
    top_two = ordered_top_two(base_probabilities)
    overridden = np.zeros(len(predictions), dtype=bool)
    counts: dict[str, int] = {}
    for key, config in pair_gates.items():
        first, second = pair_indices(key)
        pair_rows = (
            (np.minimum(top_two[:, 0], top_two[:, 1]) == min(first, second))
            & (np.maximum(top_two[:, 0], top_two[:, 1]) == max(first, second))
        )
        if not pair_rows.any():
            counts[key] = 0
            continue
        proposed, eligible = proposal_for_pair(
            base_probabilities, expert_probabilities, first, second, config
        )
        change = pair_rows & eligible & (proposed != predictions)
        predictions[change] = proposed[change]
        overridden |= change
        counts[key] = int(change.sum())
    return predictions, overridden, counts


def tune_pair_gates(
    labels: np.ndarray,
    base_probabilities: np.ndarray,
    expert_probabilities: np.ndarray,
    args: argparse.Namespace,
) -> tuple[dict[str, dict[str, Any]], np.ndarray]:
    predictions = base_probabilities.argmax(axis=1).astype(np.int64)
    top_two = ordered_top_two(base_probabilities)
    current_score = fixed_macro_f1(labels, predictions)
    protected = set(args.protected_actions)
    pair_support: dict[str, int] = {}
    for first, second in top_two:
        if group_for_pair(int(first), int(second)) is None:
            continue
        key = pair_key(int(first), int(second))
        pair_support[key] = pair_support.get(key, 0) + 1
    gates: dict[str, dict[str, Any]] = {}
    for key, support in sorted(pair_support.items(), key=lambda item: -item[1]):
        first, second = pair_indices(key)
        if ACTIONS[first] in protected or ACTIONS[second] in protected:
            continue
        if support < args.min_pair_support:
            continue
        pair_rows = (
            (np.minimum(top_two[:, 0], top_two[:, 1]) == min(first, second))
            & (np.maximum(top_two[:, 0], top_two[:, 1]) == max(first, second))
        )
        best: tuple[float, dict[str, Any], np.ndarray] | None = None
        for alpha in args.alpha_grid:
            for expert_margin in args.expert_margin_grid:
                for base_margin in args.base_margin_grid:
                    config = {
                        "alpha": float(alpha),
                        "min_expert_margin": float(expert_margin),
                        "max_base_margin": float(base_margin),
                    }
                    proposed, eligible = proposal_for_pair(
                        base_probabilities,
                        expert_probabilities,
                        first,
                        second,
                        config,
                    )
                    change = pair_rows & eligible & (proposed != predictions)
                    overrides = int(change.sum())
                    if overrides < args.min_overrides:
                        continue
                    candidate = predictions.copy()
                    candidate[change] = proposed[change]
                    fixed = int(((predictions != labels) & (candidate == labels) & change).sum())
                    broken = int(((predictions == labels) & (candidate != labels) & change).sum())
                    if fixed - broken < args.min_net_gain:
                        continue
                    score = fixed_macro_f1(labels, candidate)
                    enriched = {
                        **config,
                        "calibration_support": support,
                        "calibration_overrides": overrides,
                        "calibration_fixed": fixed,
                        "calibration_broken": broken,
                        "calibration_macro_gain": score - current_score,
                    }
                    if best is None or score > best[0] + 1e-12:
                        best = score, enriched, candidate
        if best is None or best[0] - current_score < args.min_pair_macro_gain:
            continue
        previous = current_score
        current_score, config, predictions = best
        gates[key] = config
        print(
            f"gate_selected={key} support={support} "
            f"overrides={config['calibration_overrides']} "
            f"fixed={config['calibration_fixed']} broken={config['calibration_broken']} "
            f"macro_gain={current_score-previous:.6f} "
            f"alpha={config['alpha']:.2f} expert_margin={config['min_expert_margin']:.2f} "
            f"base_margin={config['max_base_margin']:.2f}"
        )
    return gates, predictions


def evaluation_summary(
    labels: np.ndarray,
    base_probabilities: np.ndarray,
    predictions: np.ndarray,
    overridden: np.ndarray,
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
    fixed = int(((base_predictions != labels) & (predictions == labels)).sum())
    broken = int(((base_predictions == labels) & (predictions != labels)).sum())
    base_macro = fixed_macro_f1(labels, base_predictions)
    reranked_macro = fixed_macro_f1(labels, predictions)
    return {
        "rows": len(labels),
        "base_macro_f1": base_macro,
        "reranked_macro_f1": reranked_macro,
        "delta_macro_f1": reranked_macro - base_macro,
        "base_accuracy": float(accuracy_score(labels, base_predictions)),
        "reranked_accuracy": float(accuracy_score(labels, predictions)),
        "top2_coverage": float(in_top_two.mean()),
        "top2_oracle_macro_f1": fixed_macro_f1(labels, oracle),
        "overrides": int(overridden.sum()),
        "fixed": fixed,
        "broken": broken,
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
    print(f"{name}_per_class_f1:")
    for action in ACTIONS:
        row = summary["per_class"][action]
        print(
            f"  {action:18s} base={row['base_f1']:.6f} "
            f"reranked={row['reranked_f1']:.6f} delta={row['delta']:+.6f}"
        )


def save_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def save_artifact(path: Path, artifact: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, path, compress=3)
    print(f"artifact_saved={path} size_mb={path.stat().st_size/(1024*1024):.1f}")


def validate(args: argparse.Namespace) -> None:
    started = time.monotonic()
    samples, labels, groups = load_training_rows(args.data_dir, args.limit)
    validate_cache_alignment(samples, args.cache_path, args.limit is not None)
    base_probabilities = cached_model11_probabilities(
        args.cache_path,
        args.head_dir,
        len(samples),
        args.head_batch_size,
        args.correction_weight,
    )
    feature_artifact = joblib.load(args.lr_model_path)
    features = transform_features(samples, feature_artifact)
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=args.valid_size, random_state=args.seed
    )
    train_indices, valid_indices = next(
        splitter.split(labels, labels, groups=groups)
    )
    nested = GroupShuffleSplit(
        n_splits=1, test_size=args.audit_fraction, random_state=args.seed + 101
    )
    calibration_relative, audit_relative = next(
        nested.split(
            valid_indices,
            labels[valid_indices],
            groups=groups[valid_indices],
        )
    )
    calibration_indices = valid_indices[calibration_relative]
    audit_indices = valid_indices[audit_relative]
    if (
        set(groups[train_indices]) & set(groups[calibration_indices])
        or set(groups[train_indices]) & set(groups[audit_indices])
        or set(groups[calibration_indices]) & set(groups[audit_indices])
    ):
        raise RuntimeError("Session leakage in experiment-18 partitions")
    print(
        f"split=train:{len(train_indices):,} calibration:{len(calibration_indices):,} "
        f"audit:{len(audit_indices):,} sessions={len(set(groups)):,}"
    )
    print(
        "WARNING: cached model-11 probabilities can come from a train-full base; "
        "absolute scores below are proxy scores. Pair experts themselves are "
        "trained on disjoint session groups."
    )
    experts = fit_group_experts(features, labels, train_indices, args)
    calibration_expert = expert_probability_matrix(
        features[calibration_indices], experts
    )
    pair_gates, calibration_predictions = tune_pair_gates(
        labels[calibration_indices],
        base_probabilities[calibration_indices],
        calibration_expert,
        args,
    )
    calibration_base = base_probabilities[calibration_indices]
    calibration_override = calibration_predictions != calibration_base.argmax(axis=1)
    calibration_summary = evaluation_summary(
        labels[calibration_indices],
        calibration_base,
        calibration_predictions,
        calibration_override,
    )
    audit_expert = expert_probability_matrix(features[audit_indices], experts)
    audit_predictions, audit_override, audit_counts = apply_pair_gates(
        base_probabilities[audit_indices], audit_expert, pair_gates
    )
    audit_summary = evaluation_summary(
        labels[audit_indices],
        base_probabilities[audit_indices],
        audit_predictions,
        audit_override,
    )
    approved = bool(
        pair_gates
        and audit_summary["delta_macro_f1"] >= args.min_audit_gain
        and audit_summary["fixed"] > audit_summary["broken"]
    )
    print_summary("calibration", calibration_summary)
    print_summary("proxy_audit", audit_summary)
    print(f"audit_pair_override_counts={json.dumps(audit_counts, ensure_ascii=False)}")
    print(
        f"quality_gate={'PASS' if approved else 'FAIL'} "
        f"required_delta={args.min_audit_gain:.6f} selected_pairs={len(pair_gates)}"
    )
    artifact = {
        "schema_version": 1,
        "experiment": "18_conditional_pair_reranker",
        "actions": ACTIONS,
        "expert_groups": EXPERT_GROUPS,
        "experts": experts,
        "pair_gates": pair_gates,
        "protected_actions": list(args.protected_actions),
        "approved": approved,
        "trained_on_full": False,
        "proxy_audit": True,
        "feature_artifact_sha256": sha256_file(args.lr_model_path),
        "calibration": calibration_summary,
        "audit": audit_summary,
        "audit_pair_override_counts": audit_counts,
        "settings": {
            "valid_size": args.valid_size,
            "audit_fraction": args.audit_fraction,
            "seed": args.seed,
            "expert_c": args.expert_c,
            "solver": args.solver,
            "max_iter": args.max_iter,
            "tol": args.tol,
            "protected_actions": list(args.protected_actions),
            "correction_weight_override": args.correction_weight,
            "min_audit_gain": args.min_audit_gain,
        },
    }
    save_artifact(args.validation_out, artifact)
    metrics_path = args.validation_out.with_suffix(".metrics.json")
    save_json(
        metrics_path,
        {key: value for key, value in artifact.items() if key != "experts"},
    )
    print(f"elapsed_min={(time.monotonic()-started)/60:.2f}")


def train_full(args: argparse.Namespace) -> None:
    started = time.monotonic()
    validation_artifact = joblib.load(args.validation_out)
    if tuple(validation_artifact.get("actions", ())) != ACTIONS:
        raise ValueError("Validation artifact action order mismatch")
    if not validation_artifact.get("approved", False) and not args.allow_unapproved:
        raise RuntimeError(
            "Experiment 18 did not pass the proxy-audit quality gate. "
            "Set ALLOW_UNAPPROVED_18=1 only for intentional diagnostics."
        )
    settings = validation_artifact.get("settings", {})
    expected = {
        "expert_c": args.expert_c,
        "solver": args.solver,
        "max_iter": args.max_iter,
        "tol": args.tol,
        "protected_actions": list(args.protected_actions),
    }
    mismatched = {
        key: {"validated": settings.get(key), "requested": value}
        for key, value in expected.items()
        if settings.get(key) != value
    }
    if mismatched:
        raise ValueError(
            "Expert settings changed after validation: "
            + json.dumps(mismatched, ensure_ascii=False, sort_keys=True)
        )
    samples, labels, _ = load_training_rows(args.data_dir, args.limit)
    feature_artifact = joblib.load(args.lr_model_path)
    if sha256_file(args.lr_model_path) != validation_artifact["feature_artifact_sha256"]:
        raise ValueError("LR feature artifact changed after validation")
    features = transform_features(samples, feature_artifact)
    all_indices = np.arange(len(samples))
    experts = fit_group_experts(features, labels, all_indices, args)
    artifact = {
        **validation_artifact,
        "experts": experts,
        "trained_on_full": args.limit is None,
        "full_rows": len(samples),
    }
    save_artifact(args.model_out, artifact)
    print(f"elapsed_min={(time.monotonic()-started)/60:.2f}")


def predict_with_reranker(
    samples: list[dict[str, Any]],
    reranker_artifact: dict[str, Any],
    base_probabilities: np.ndarray,
    feature_artifact: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    if tuple(reranker_artifact.get("actions", ())) != ACTIONS:
        raise ValueError("Reranker action order mismatch")
    if not reranker_artifact.get("trained_on_full", False):
        raise ValueError("Submission requires a train-full reranker artifact")
    features = transform_features(samples, feature_artifact)
    expert_probabilities = expert_probability_matrix(
        features, reranker_artifact["experts"]
    )
    predictions, overridden, pair_counts = apply_pair_gates(
        base_probabilities,
        expert_probabilities,
        reranker_artifact["pair_gates"],
    )
    stats = {
        "rows": len(samples),
        "overrides": int(overridden.sum()),
        "override_rate": float(overridden.mean()) if len(overridden) else 0.0,
        "pair_counts": pair_counts,
    }
    return predictions, stats


def write_submission(args: argparse.Namespace) -> None:
    samples = load_jsonl(args.data_dir / "test.jsonl")
    reranker_artifact = joblib.load(args.model_out)
    validated_correction = reranker_artifact.get("settings", {}).get(
        "correction_weight_override"
    )
    if validated_correction != args.correction_weight:
        raise ValueError(
            "Correction weight differs from validation: "
            f"validated={validated_correction} requested={args.correction_weight}"
        )
    if sha256_file(args.lr_model_path) != reranker_artifact["feature_artifact_sha256"]:
        raise ValueError("LR feature artifact does not match reranker training")
    feature_artifact = joblib.load(args.lr_model_path)
    base_probabilities = predict_probabilities(
        samples,
        args.base_model_dir,
        args.head_dir,
        args.inference_batch_size,
        args.correction_weight,
    )
    predictions, stats = predict_with_reranker(
        samples, reranker_artifact, base_probabilities, feature_artifact
    )
    prediction_map = {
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
            writer.writerow({"id": row["id"], "action": prediction_map[row["id"]]})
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
        "--lr-model-path", type=Path, default=Path("./artifacts/lr_05_context_tfidf.joblib")
    )
    parser.add_argument(
        "--validation-out", type=Path, default=Path("./artifacts/reranker_18_validation.joblib")
    )
    parser.add_argument(
        "--model-out", type=Path, default=Path("./artifacts/reranker_18_full.joblib")
    )
    parser.add_argument(
        "--submission-out", type=Path, default=Path("./output/reranker_18_submission.csv")
    )
    parser.add_argument("--valid-size", type=float, default=0.2)
    parser.add_argument("--audit-fraction", type=float, default=0.5)
    parser.add_argument("--expert-c", type=float, default=2.5)
    parser.add_argument("--solver", choices=("lbfgs", "saga"), default="lbfgs")
    parser.add_argument("--max-iter", type=int, default=250)
    parser.add_argument("--tol", type=float, default=1e-4)
    parser.add_argument("--head-batch-size", type=int, default=4096)
    parser.add_argument("--inference-batch-size", type=int, default=8)
    parser.add_argument("--correction-weight", type=float, default=None)
    parser.add_argument("--alpha-grid", default="0.25,0.5,0.75,1.0,1.5,2.0,3.0")
    parser.add_argument("--expert-margin-grid", default="0.0,0.05,0.10,0.15,0.20,0.25")
    parser.add_argument("--base-margin-grid", default="0.03,0.05,0.08,0.12,0.20,0.35,1.0")
    parser.add_argument("--min-pair-support", type=int, default=80)
    parser.add_argument("--min-overrides", type=int, default=15)
    parser.add_argument("--min-net-gain", type=int, default=2)
    parser.add_argument("--min-pair-macro-gain", type=float, default=2e-4)
    parser.add_argument("--min-audit-gain", type=float, default=0.01)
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
    if not 0.0 < args.valid_size < 1.0:
        raise ValueError("--valid-size must be between 0 and 1")
    if not 0.0 < args.audit_fraction < 1.0:
        raise ValueError("--audit-fraction must be between 0 and 1")
    if args.min_audit_gain < 0:
        raise ValueError("--min-audit-gain must be non-negative")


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
