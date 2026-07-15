"""Experiment 26: field-separated sparse text expert gated over model 21.

The sparse expert deliberately uses a different representation from the dense
Transformer. Prompt/history word and character n-grams are fitted separately.
It may replace model-21 only on disagreements accepted by a nested, session-OOF
binary gate. Exact/fuzzy retrieval is intentionally excluded after experiment
22 showed insufficient session-disjoint precision and coverage.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import re
import time
import unicodedata
from pathlib import Path, PurePosixPath
from typing import Any

import joblib
import numpy as np
import torch
from safetensors.torch import load_file
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import LinearSVC

import attention_residual_21 as r21
from mdeberta_06_multimodal import ACTIONS, ACTION_TO_LABEL, load_jsonl
from rf_04_context_meta import result_status, safe_dict, safe_list, session_id


CODE_BLOCK_RE = re.compile(r"```[\s\S]*?```", re.MULTILINE)
URL_RE = re.compile(r"\b(?:https?://|www\.)\S+", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b")
UUID_RE = re.compile(
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}\b",
    re.IGNORECASE,
)
HEX_RE = re.compile(r"\b(?:0x)?[0-9a-f]{12,}\b", re.IGNORECASE)
PATH_RE = re.compile(
    r"(?:(?:[A-Za-z]:[\\/]|\.\.?[\\/]|/)[^\s'\"<>]+|(?:[\w.@+-]+[\\/]){1,}[\w.@+-]+)"
)
NUMBER_RE = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w.])")
SPACE_RE = re.compile(r"\s+")
PROTECTED_DEFAULT = ("edit_file", "write_file", "respond_only")


def normalize_path(match: re.Match[str]) -> str:
    raw = match.group(0).replace("\\", "/").rstrip(".,;:!?)]}")
    suffix = PurePosixPath(raw).suffix.lower()
    if suffix and 1 < len(suffix) <= 10 and suffix[1:].isalnum():
        return f" <PATH{suffix}> "
    return " <PATH> "


def normalize_lexical(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    text = CODE_BLOCK_RE.sub(" <CODE> ", text)
    text = URL_RE.sub(" <URL> ", text)
    text = EMAIL_RE.sub(" <EMAIL> ", text)
    text = UUID_RE.sub(" <UUID> ", text)
    text = HEX_RE.sub(" <HEX> ", text)
    text = PATH_RE.sub(normalize_path, text)
    text = NUMBER_RE.sub(" <NUM> ", text)
    return SPACE_RE.sub(" ", text).strip() or "<EMPTY>"


def raw_lexical(value: Any) -> str:
    return SPACE_RE.sub(
        " ", unicodedata.normalize("NFKC", str(value or "")).casefold()
    ).strip() or "<EMPTY>"


def open_extension(path: str) -> str:
    name = PurePosixPath(path.replace("\\", "/")).name.lower()
    return PurePosixPath(name).suffix or name or "<none>"


def sparse_views(
    sample: dict[str, Any], recent_events: int
) -> tuple[str, str]:
    prompt = sample.get("current_prompt", "")
    prompt_view = (
        "[PROMPT_RAW] " + raw_lexical(prompt) + "\n[PROMPT_ABSTRACT] " + normalize_lexical(prompt)
    )

    events = [
        event
        for event in safe_list(sample.get("history"))[-recent_events:]
        if isinstance(event, dict)
    ]
    history_parts: list[str] = []
    user_offset = 0
    action_offset = 0
    for event in reversed(events):
        role = event.get("role")
        if role == "user":
            history_parts.append(
                f"[USER_BACK_{user_offset}] {normalize_lexical(event.get('content', ''))}"
            )
            user_offset += 1
        elif role == "assistant_action":
            name = str(event.get("name", "unknown"))
            args_text = json.dumps(
                event.get("args", {}), ensure_ascii=False, sort_keys=True
            )[:400]
            result = str(event.get("result_summary", ""))[:500]
            history_parts.append(
                f"[ACTION_BACK_{action_offset}={name}] [RESULT={result_status(result)}] "
                f"{normalize_lexical(args_text)} {normalize_lexical(result)}"
            )
            action_offset += 1

    meta = safe_dict(sample.get("session_meta"))
    workspace = safe_dict(meta.get("workspace"))
    mix = safe_dict(workspace.get("language_mix"))
    numeric_mix = {
        str(key): float(value)
        for key, value in mix.items()
        if isinstance(value, (int, float))
    }
    primary = max(numeric_mix, key=numeric_mix.get) if numeric_mix else "<none>"
    extensions = " ".join(
        f"open_ext={open_extension(str(path))}"
        for path in safe_list(workspace.get("open_files"))
    )
    turn = int(meta.get("turn_index", 0) or 0)
    history_parts.append(
        "[META] "
        f"tier={meta.get('user_tier', '<none>')} "
        f"language_pref={meta.get('language_pref', '<none>')} "
        f"primary_language={primary} ci={workspace.get('last_ci_status', '<none>')} "
        f"git_dirty={int(bool(workspace.get('git_dirty', False)))} "
        f"turn_bucket={min(turn // 2, 8)} {extensions}"
    )
    return prompt_view, "\n".join(history_parts) or "<NO_HISTORY>"


def make_vectorizers(args: argparse.Namespace) -> dict[str, TfidfVectorizer]:
    common = {
        "min_df": args.min_df,
        "sublinear_tf": True,
        "strip_accents": None,
        "dtype": np.float32,
    }
    return {
        "prompt_word": TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            max_features=args.prompt_word_features,
            **common,
        ),
        "prompt_char": TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            max_features=args.prompt_char_features,
            **common,
        ),
        "history_word": TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            max_features=args.history_word_features,
            **common,
        ),
        "history_char": TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            max_features=args.history_char_features,
            **common,
        ),
    }


def feature_weights(args: argparse.Namespace) -> dict[str, float]:
    return {
        "prompt_word": args.prompt_word_weight,
        "prompt_char": args.prompt_char_weight,
        "history_word": args.history_word_weight,
        "history_char": args.history_char_weight,
    }


def fit_sparse_model(
    samples: list[dict[str, Any]], labels: np.ndarray, args: argparse.Namespace
) -> dict[str, Any]:
    views = [sparse_views(sample, args.recent_events) for sample in samples]
    prompts = [row[0] for row in views]
    histories = [row[1] for row in views]
    vectorizers = make_vectorizers(args)
    weights = feature_weights(args)
    matrices = []
    for name, vectorizer in vectorizers.items():
        values = prompts if name.startswith("prompt") else histories
        matrix = vectorizer.fit_transform(values).tocsr()
        if weights[name] != 1.0:
            matrix = matrix.multiply(weights[name]).tocsr()
        matrices.append(matrix)
    features = sparse.hstack(matrices, format="csr", dtype=np.float32)
    class_weight = None if args.sparse_class_weight == "none" else "balanced"
    classifier = LinearSVC(
        C=args.sparse_c,
        class_weight=class_weight,
        dual="auto",
        max_iter=args.sparse_max_iter,
        tol=args.sparse_tol,
        random_state=args.seed,
    )
    classifier.fit(features, labels)
    print(
        f"sparse_fit rows={len(samples):,} features={features.shape[1]:,} "
        f"nnz={features.nnz:,} iterations={np.asarray(classifier.n_iter_).tolist()}"
    )
    return {
        "vectorizers": vectorizers,
        "weights": weights,
        "recent_events": args.recent_events,
        "classifier": classifier,
    }


def transform_sparse_model(
    samples: list[dict[str, Any]], artifact: dict[str, Any]
) -> sparse.csr_matrix:
    views = [sparse_views(sample, int(artifact["recent_events"])) for sample in samples]
    prompts = [row[0] for row in views]
    histories = [row[1] for row in views]
    matrices = []
    for name, vectorizer in artifact["vectorizers"].items():
        values = prompts if name.startswith("prompt") else histories
        matrix = vectorizer.transform(values).tocsr()
        weight = float(artifact["weights"][name])
        if weight != 1.0:
            matrix = matrix.multiply(weight).tocsr()
        matrices.append(matrix)
    return sparse.hstack(matrices, format="csr", dtype=np.float32)


def sparse_decision(
    samples: list[dict[str, Any]], artifact: dict[str, Any]
) -> np.ndarray:
    features = transform_sparse_model(samples, artifact)
    classifier = artifact["classifier"]
    raw = np.asarray(classifier.decision_function(features), dtype=np.float32)
    output = np.full((len(samples), len(ACTIONS)), -20.0, dtype=np.float32)
    for source, class_index in enumerate(classifier.classes_):
        output[:, int(class_index)] = raw[:, source]
    return output


def row_standardize(values: np.ndarray) -> np.ndarray:
    centered = values.astype(np.float32) - values.mean(axis=1, keepdims=True)
    scale = centered.std(axis=1, keepdims=True)
    return centered / np.maximum(scale, 1e-4)


def softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - values.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def top_margin(values: np.ndarray) -> np.ndarray:
    top = np.partition(values, kth=-2, axis=1)[:, -2:]
    return top[:, 1] - top[:, 0]


def gate_features(
    base_logits: np.ndarray, sparse_logits: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    base = row_standardize(base_logits)
    expert = row_standardize(sparse_logits)
    base_prediction = base.argmax(axis=1).astype(np.int64)
    sparse_prediction = expert.argmax(axis=1).astype(np.int64)
    rows = np.arange(len(base))
    base_probability = softmax(base)
    sparse_probability = softmax(expert)
    base_entropy = -(base_probability * np.log(np.clip(base_probability, 1e-8, 1.0))).sum(axis=1)
    sparse_entropy = -(
        sparse_probability * np.log(np.clip(sparse_probability, 1e-8, 1.0))
    ).sum(axis=1)
    scalars = np.column_stack(
        (
            top_margin(base),
            top_margin(expert),
            base[rows, base_prediction],
            base[rows, sparse_prediction],
            expert[rows, sparse_prediction],
            expert[rows, base_prediction],
            base_entropy,
            sparse_entropy,
        )
    ).astype(np.float32)
    base_onehot = np.eye(len(ACTIONS), dtype=np.float32)[base_prediction]
    sparse_onehot = np.eye(len(ACTIONS), dtype=np.float32)[sparse_prediction]
    pair = np.zeros((len(base), len(ACTIONS) ** 2), dtype=np.float32)
    pair[rows, base_prediction * len(ACTIONS) + sparse_prediction] = 1.0
    features = np.hstack(
        (base, expert, expert - base, scalars, base_onehot, sparse_onehot, pair)
    ).astype(np.float32, copy=False)
    return features, base_prediction, sparse_prediction


def eligible_disagreements(
    base_prediction: np.ndarray,
    sparse_prediction: np.ndarray,
    protected_indices: tuple[int, ...],
) -> np.ndarray:
    protected = np.asarray(protected_indices, dtype=np.int64)
    return (
        (base_prediction != sparse_prediction)
        & ~np.isin(base_prediction, protected)
        & ~np.isin(sparse_prediction, protected)
    )


def fit_gate_model(
    features: np.ndarray,
    labels: np.ndarray,
    sparse_prediction: np.ndarray,
    rows: np.ndarray,
    args: argparse.Namespace,
) -> LogisticRegression:
    targets = (labels[rows] == sparse_prediction[rows]).astype(np.int64)
    if len(np.unique(targets)) != 2:
        raise ValueError("Gate training requires both positive and negative disagreements")
    model = LogisticRegression(
        C=args.gate_c,
        class_weight="balanced",
        solver="liblinear",
        max_iter=args.gate_max_iter,
        tol=args.gate_tol,
        random_state=args.seed,
    )
    model.fit(features[rows], targets)
    return model


def positive_probability(model: LogisticRegression, features: np.ndarray) -> np.ndarray:
    column = int(np.flatnonzero(model.classes_ == 1)[0])
    return model.predict_proba(features)[:, column].astype(np.float32)


def apply_thresholds(
    base_prediction: np.ndarray,
    sparse_prediction: np.ndarray,
    gate_probability: np.ndarray,
    thresholds: np.ndarray,
    eligible: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    change = eligible & (
        gate_probability >= thresholds[np.asarray(sparse_prediction, dtype=np.int64)]
    )
    output = base_prediction.copy()
    output[change] = sparse_prediction[change]
    return output, change


def tune_thresholds(
    labels: np.ndarray,
    base_prediction: np.ndarray,
    sparse_prediction: np.ndarray,
    gate_probability: np.ndarray,
    eligible: np.ndarray,
    tune_rows: np.ndarray,
    protected_indices: tuple[int, ...],
    args: argparse.Namespace,
) -> np.ndarray:
    thresholds = np.full(len(ACTIONS), 1.1, dtype=np.float32)
    protected = set(protected_indices)
    tune_mask = np.zeros(len(labels), dtype=bool)
    tune_mask[tune_rows] = True
    base_score = r21.fixed_macro_f1(labels[tune_mask], base_prediction[tune_mask])
    current_score = base_score
    values = np.asarray(args.gate_threshold_grid, dtype=np.float32)
    for _ in range(args.gate_calibration_rounds):
        changed_any = False
        for class_index in range(len(ACTIONS)):
            if class_index in protected:
                continue
            original = float(thresholds[class_index])
            best_threshold = original
            best_score = current_score
            for threshold in values:
                candidate_thresholds = thresholds.copy()
                candidate_thresholds[class_index] = threshold
                candidate, changes = apply_thresholds(
                    base_prediction,
                    sparse_prediction,
                    gate_probability,
                    candidate_thresholds,
                    eligible,
                )
                class_changes = (
                    changes
                    & tune_mask
                    & (sparse_prediction == class_index)
                )
                count = int(class_changes.sum())
                if count < args.min_class_overrides:
                    continue
                fixed = int(
                    ((base_prediction != labels) & (candidate == labels) & class_changes).sum()
                )
                broken = int(
                    ((base_prediction == labels) & (candidate != labels) & class_changes).sum()
                )
                if fixed - broken < args.min_class_net_gain:
                    continue
                score = r21.fixed_macro_f1(labels[tune_mask], candidate[tune_mask])
                if score > best_score + 1e-12:
                    best_score = score
                    best_threshold = float(threshold)
            thresholds[class_index] = best_threshold
            if best_threshold != original:
                current_score = best_score
                changed_any = True
        if not changed_any:
            break
    return thresholds


def nested_gate_oof(
    labels: np.ndarray,
    fold_ids: np.ndarray,
    features: np.ndarray,
    base_prediction: np.ndarray,
    sparse_prediction: np.ndarray,
    protected_indices: tuple[int, ...],
    args: argparse.Namespace,
) -> tuple[np.ndarray, list[list[float]], np.ndarray, LogisticRegression]:
    eligible = eligible_disagreements(
        base_prediction, sparse_prediction, protected_indices
    )
    final_prediction = base_prediction.copy()
    fold_thresholds: list[list[float]] = []
    folds = sorted(set(int(value) for value in fold_ids))
    for held_fold in folds:
        outer_train = fold_ids != held_fold
        outer_valid = fold_ids == held_fold
        inner_probability = np.zeros(len(labels), dtype=np.float32)
        for inner_fold in folds:
            if inner_fold == held_fold:
                continue
            inner_valid = outer_train & (fold_ids == inner_fold) & eligible
            inner_train = outer_train & (fold_ids != inner_fold) & eligible
            model = fit_gate_model(
                features,
                labels,
                sparse_prediction,
                np.flatnonzero(inner_train),
                args,
            )
            inner_probability[inner_valid] = positive_probability(
                model, features[inner_valid]
            )
        thresholds = tune_thresholds(
            labels,
            base_prediction,
            sparse_prediction,
            inner_probability,
            eligible,
            np.flatnonzero(outer_train),
            protected_indices,
            args,
        )
        outer_model = fit_gate_model(
            features,
            labels,
            sparse_prediction,
            np.flatnonzero(outer_train & eligible),
            args,
        )
        held_eligible = outer_valid & eligible
        held_probability = np.zeros(len(labels), dtype=np.float32)
        held_probability[held_eligible] = positive_probability(
            outer_model, features[held_eligible]
        )
        held_prediction, _ = apply_thresholds(
            base_prediction,
            sparse_prediction,
            held_probability,
            thresholds,
            held_eligible,
        )
        final_prediction[outer_valid] = held_prediction[outer_valid]
        fold_thresholds.append(thresholds.tolist())
        enabled = [ACTIONS[i] for i, value in enumerate(thresholds) if value <= 1.0]
        print(
            f"gate_outer_fold={held_fold+1}/{len(folds)} "
            f"eligible={int(held_eligible.sum()):,} enabled={enabled}"
        )

    deployment_probability = np.zeros(len(labels), dtype=np.float32)
    for held_fold in folds:
        train_mask = (fold_ids != held_fold) & eligible
        valid_mask = (fold_ids == held_fold) & eligible
        model = fit_gate_model(
            features,
            labels,
            sparse_prediction,
            np.flatnonzero(train_mask),
            args,
        )
        deployment_probability[valid_mask] = positive_probability(
            model, features[valid_mask]
        )
    deployment_thresholds = tune_thresholds(
        labels,
        base_prediction,
        sparse_prediction,
        deployment_probability,
        eligible,
        np.arange(len(labels)),
        protected_indices,
        args,
    )
    deployment_model = fit_gate_model(
        features,
        labels,
        sparse_prediction,
        np.flatnonzero(eligible),
        args,
    )
    return final_prediction, fold_thresholds, deployment_thresholds, deployment_model


@torch.no_grad()
def reconstruct_model21_oof(
    labels: np.ndarray,
    groups: np.ndarray,
    raw_cached: dict[str, torch.Tensor],
    artifact: dict[str, Any],
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
    states = artifact.get("model_states", [])
    if tuple(artifact.get("actions", ())) != tuple(ACTIONS) or len(states) < 2:
        raise ValueError("Invalid experiment-21 validation artifact")
    settings = artifact["settings"]
    fold_ids, splits = r21.fold_splits(
        labels, groups, len(states), int(settings.get("seed", 42))
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    features = {
        name: raw_cached[name].to(device)
        for name in ("fusion", "events", "event_roles", "event_mask", "base_logits")
    }
    oof = raw_cached["base_logits"].float().numpy()
    for fold, ((_, valid_rows), state) in enumerate(zip(splits, states, strict=True), start=1):
        model = r21.restore_model(state, settings).to(device).eval()
        logits, gates = r21.predict_adapter(model, features, valid_rows, batch_size)
        oof[valid_rows] = logits
        print(
            f"base21_oof_fold={fold}/{len(states)} valid={len(valid_rows):,} "
            f"mean_gate={gates.mean():.4f}"
        )
        del model
    oof = r21.apply_active_bias(
        oof,
        raw_cached["base_logits"].float().numpy(),
        np.asarray(artifact["class_bias"], dtype=np.float32),
        tuple(int(value) for value in settings["protected_indices"]),
    )
    return oof, fold_ids, splits


def prediction_logits(base_logits: np.ndarray, predictions: np.ndarray) -> np.ndarray:
    output = base_logits.copy()
    base_prediction = base_logits.argmax(axis=1)
    changed = predictions != base_prediction
    if changed.any():
        rows = np.flatnonzero(changed)
        output[rows, predictions[rows]] = base_logits[rows].max(axis=1) + 1.0
    return output


def load_rows(
    data_dir: Path,
) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray]:
    return r21.load_training_rows(data_dir, None)


def validate(args: argparse.Namespace) -> None:
    started = time.monotonic()
    samples, labels, groups = load_rows(args.data_dir)
    r21.validate_cache(samples, args.raw_cache)
    raw_cached = load_file(args.raw_cache, device="cpu")
    base_artifact = joblib.load(args.base21_validation)
    base_logits, fold_ids, splits = reconstruct_model21_oof(
        labels, groups, raw_cached, base_artifact, args.inference_batch_size
    )
    base_prediction = base_logits.argmax(axis=1)
    print(f"base21_oof_macro_f1={r21.fixed_macro_f1(labels, base_prediction):.6f}")

    sparse_oof = np.zeros((len(labels), len(ACTIONS)), dtype=np.float32)
    for fold, (train_rows, valid_rows) in enumerate(splits, start=1):
        train_samples = [samples[int(row)] for row in train_rows]
        valid_samples = [samples[int(row)] for row in valid_rows]
        model = fit_sparse_model(train_samples, labels[train_rows], args)
        sparse_oof[valid_rows] = sparse_decision(valid_samples, model)
        fold_score = r21.fixed_macro_f1(
            labels[valid_rows], sparse_oof[valid_rows].argmax(axis=1)
        )
        print(
            f"sparse_oof_fold={fold}/{len(splits)} train={len(train_rows):,} "
            f"valid={len(valid_rows):,} macro_f1={fold_score:.6f}"
        )
        del model, train_samples, valid_samples
        gc.collect()
    sparse_prediction = sparse_oof.argmax(axis=1)
    sparse_score = r21.fixed_macro_f1(labels, sparse_prediction)
    print(
        f"sparse_oof_macro_f1={sparse_score:.6f} "
        f"accuracy={accuracy_score(labels, sparse_prediction):.6f}"
    )

    features, checked_base, checked_sparse = gate_features(base_logits, sparse_oof)
    if not np.array_equal(checked_base, base_prediction):
        raise RuntimeError("Gate feature construction changed base predictions")
    if not np.array_equal(checked_sparse, sparse_prediction):
        raise RuntimeError("Gate feature construction changed sparse predictions")
    protected_indices = tuple(ACTION_TO_LABEL[action] for action in args.protected_actions)
    final_prediction, fold_thresholds, thresholds, gate_model = nested_gate_oof(
        labels,
        fold_ids,
        features,
        base_prediction,
        sparse_prediction,
        protected_indices,
        args,
    )
    final_logits = prediction_logits(base_logits, final_prediction)
    summary = r21.evaluation_summary(labels, base_logits, final_logits, fold_ids)
    r21.print_summary(summary)
    enabled = [ACTIONS[index] for index, value in enumerate(thresholds) if value <= 1.0]
    print(
        f"deployment_gate enabled={enabled} "
        f"thresholds={thresholds.round(3).tolist()}"
    )
    approved = bool(
        summary["delta_macro_f1"] >= args.min_oof_gain
        and summary["positive_folds"] >= args.required_positive_folds
        and summary["fixed"] > summary["broken"]
        and bool(enabled)
    )
    print(
        f"quality_gate={'PASS' if approved else 'FAIL'} "
        f"required_delta={args.min_oof_gain:.6f}"
    )
    artifact = {
        "schema_version": 1,
        "experiment": "26_field_sparse_nested_confidence_gate",
        "actions": ACTIONS,
        "approved": approved,
        "trained_on_full": False,
        "base_experiment": 21,
        "retrieval_enabled": False,
        "protected_actions": args.protected_actions,
        "protected_indices": protected_indices,
        "gate_thresholds": thresholds,
        "fold_gate_thresholds": fold_thresholds,
        "gate_model": gate_model,
        "sparse_oof_macro_f1": sparse_score,
        "oof": summary,
        "settings": {
            "recent_events": args.recent_events,
            "min_df": args.min_df,
            "prompt_word_features": args.prompt_word_features,
            "prompt_char_features": args.prompt_char_features,
            "history_word_features": args.history_word_features,
            "history_char_features": args.history_char_features,
            "prompt_word_weight": args.prompt_word_weight,
            "prompt_char_weight": args.prompt_char_weight,
            "history_word_weight": args.history_word_weight,
            "history_char_weight": args.history_char_weight,
            "sparse_c": args.sparse_c,
            "sparse_class_weight": args.sparse_class_weight,
            "seed": args.seed,
        },
    }
    args.validation_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, args.validation_out, compress=3)
    metrics = {**artifact, "gate_model": "binary disagreement LogisticRegression"}
    args.validation_out.with_suffix(".metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    print(
        f"validation_artifact_saved={args.validation_out} "
        f"elapsed_min={(time.monotonic()-started)/60:.1f}"
    )


def train_full(args: argparse.Namespace) -> None:
    validation = joblib.load(args.validation_out)
    if not validation.get("approved", False) and not args.allow_unapproved:
        raise RuntimeError(
            "Experiment 26 did not pass its OOF gate. Set ALLOW_UNAPPROVED_26=1 "
            "only for a diagnostic submission."
        )
    samples, labels, _ = load_rows(args.data_dir)
    sparse_model = fit_sparse_model(samples, labels, args)
    artifact = {
        **validation,
        "trained_on_full": True,
        "sparse_model": sparse_model,
        "training_strategy": "full_sparse_plus_nested_oof_gate",
    }
    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, args.model_out, compress=3)
    print(
        f"model_saved={args.model_out} size_mb={args.model_out.stat().st_size/(1024*1024):.1f} "
        f"approved={artifact['approved']}"
    )


def infer_predictions(
    samples: list[dict[str, Any]],
    base_logits: np.ndarray,
    artifact: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sparse_logits = sparse_decision(samples, artifact["sparse_model"])
    features, base_prediction, sparse_prediction = gate_features(base_logits, sparse_logits)
    eligible = eligible_disagreements(
        base_prediction,
        sparse_prediction,
        tuple(int(value) for value in artifact["protected_indices"]),
    )
    probability = np.zeros(len(samples), dtype=np.float32)
    probability[eligible] = positive_probability(
        artifact["gate_model"], features[eligible]
    )
    prediction, changed = apply_thresholds(
        base_prediction,
        sparse_prediction,
        probability,
        np.asarray(artifact["gate_thresholds"], dtype=np.float32),
        eligible,
    )
    return prediction, changed, sparse_prediction


def write_submission(args: argparse.Namespace) -> None:
    artifact = joblib.load(args.model_out)
    base_artifact = joblib.load(args.base21_model)
    if not artifact.get("trained_on_full", False):
        raise ValueError("Prediction requires a trained experiment-26 artifact")
    if not base_artifact.get("trained_on_full", False):
        raise ValueError("Prediction requires a promoted experiment-21 artifact")
    samples = load_jsonl(args.data_dir / "test.jsonl")
    raw_features = r21.extract_features(
        samples,
        args.base_model_dir,
        args.head_dir,
        args.extract_batch_size,
        int(base_artifact["settings"]["max_events"]),
        base_artifact["settings"].get("correction_weight_override"),
    )
    base_logits = r21.ensemble_logits(
        raw_features, base_artifact, args.inference_batch_size
    )
    prediction, changed, sparse_prediction = infer_predictions(
        samples, base_logits, artifact
    )
    mapping = {
        str(sample.get("id", "")): ACTIONS[int(value)]
        for sample, value in zip(samples, prediction, strict=True)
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
        f"sparse_disagreements={int((base_logits.argmax(axis=1) != sparse_prediction).sum())} "
        f"gate_overrides={int(changed.sum())}"
    )


def parse_float_grid(value: str) -> tuple[float, ...]:
    output = tuple(float(item.strip()) for item in value.split(",") if item.strip())
    if not output:
        raise argparse.ArgumentTypeError("Grid must contain at least one value")
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("validate", "train-full", "predict"))
    parser.add_argument("--data-dir", type=Path, default=Path("./data"))
    parser.add_argument("--base-model-dir", type=Path, default=Path("./artifacts/mdeberta_08_recency"))
    parser.add_argument("--head-dir", type=Path, default=Path("./artifacts/mdeberta_11_cached_reuse"))
    parser.add_argument("--raw-cache", type=Path, default=Path("./artifacts/cache/attention_residual_21.safetensors"))
    parser.add_argument("--base21-validation", type=Path, default=Path("./artifacts/attention_residual_21_validation.joblib"))
    parser.add_argument("--base21-model", type=Path, default=Path("./artifacts/attention_residual_21_full.joblib"))
    parser.add_argument("--validation-out", type=Path, default=Path("./artifacts/sparse_confidence_gate_26_validation.joblib"))
    parser.add_argument("--model-out", type=Path, default=Path("./artifacts/sparse_confidence_gate_26_full.joblib"))
    parser.add_argument("--submission-out", type=Path, default=Path("./output/sparse_confidence_gate_26_submission.csv"))
    parser.add_argument("--recent-events", type=int, default=8)
    parser.add_argument("--min-df", type=int, default=2)
    parser.add_argument("--prompt-word-features", type=int, default=100_000)
    parser.add_argument("--prompt-char-features", type=int, default=120_000)
    parser.add_argument("--history-word-features", type=int, default=80_000)
    parser.add_argument("--history-char-features", type=int, default=80_000)
    parser.add_argument("--prompt-word-weight", type=float, default=1.0)
    parser.add_argument("--prompt-char-weight", type=float, default=0.8)
    parser.add_argument("--history-word-weight", type=float, default=0.65)
    parser.add_argument("--history-char-weight", type=float, default=0.45)
    parser.add_argument("--sparse-c", type=float, default=2.0)
    parser.add_argument("--sparse-class-weight", choices=("none", "balanced"), default="balanced")
    parser.add_argument("--sparse-max-iter", type=int, default=3000)
    parser.add_argument("--sparse-tol", type=float, default=1e-4)
    parser.add_argument("--gate-c", type=float, default=0.5)
    parser.add_argument("--gate-max-iter", type=int, default=500)
    parser.add_argument("--gate-tol", type=float, default=1e-4)
    parser.add_argument(
        "--gate-threshold-grid",
        type=parse_float_grid,
        default=parse_float_grid("0.50,0.55,0.60,0.65,0.70,0.75,0.80,0.85,0.90,0.95"),
    )
    parser.add_argument("--gate-calibration-rounds", type=int, default=2)
    parser.add_argument("--min-class-overrides", type=int, default=20)
    parser.add_argument("--min-class-net-gain", type=int, default=3)
    parser.add_argument("--protected-actions", default=",".join(PROTECTED_DEFAULT))
    parser.add_argument("--required-positive-folds", type=int, default=4)
    parser.add_argument("--min-oof-gain", type=float, default=0.003)
    parser.add_argument("--extract-batch-size", type=int, default=8)
    parser.add_argument("--inference-batch-size", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-unapproved", action="store_true")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    args.protected_actions = tuple(
        value.strip() for value in args.protected_actions.split(",") if value.strip()
    )
    unknown = sorted(set(args.protected_actions) - set(ACTIONS))
    if unknown:
        raise ValueError(f"Unknown protected actions: {unknown}")
    if any(not 0.0 <= value <= 1.0 for value in args.gate_threshold_grid):
        raise ValueError("Gate thresholds must be between 0 and 1")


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
