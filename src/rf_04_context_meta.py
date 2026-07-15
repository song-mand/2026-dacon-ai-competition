"""Experiment 04: history-aware text + metadata -> SVD -> Random Forest.

This experiment combines three feature families:

1. current prompt and recent history encoded with word/character TF-IDF + SVD,
2. session/workspace categorical and numeric metadata,
3. previous action counts and recent action/result state.

Examples::

    python src/rf_04_context_meta.py --data-dir ./data --mode validate
    python src/rf_04_context_meta.py --data-dir ./data --mode train-full
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any

import joblib
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import FeatureUnion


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

PATH_PATTERN = re.compile(r"(?:[\w.-]+/)+[\w.-]+|[\w.-]+\.[A-Za-z0-9]{1,8}")
FAILURE_WORDS = ("fail", "error", "exception", "traceback", "denied", "timeout")
SUCCESS_WORDS = ("pass", "success", "saved", "wrote", "patched", "completed", "ok")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("./data"))
    parser.add_argument(
        "--mode", choices=("validate", "train-full"), default="validate"
    )
    parser.add_argument(
        "--model-out",
        type=Path,
        default=Path("./artifacts/rf_04_context_meta.joblib"),
    )
    parser.add_argument(
        "--submission-out",
        type=Path,
        default=Path("./output/rf_04_submission.csv"),
    )
    parser.add_argument("--recent-events", type=int, default=6)
    parser.add_argument("--valid-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--svd-components", type=int, default=384)
    parser.add_argument("--n-estimators", type=int, default=600)
    parser.add_argument("--max-depth", type=int, default=40)
    parser.add_argument("--min-samples-leaf", type=int, default=2)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Read only the first N training rows for a quick smoke test.",
    )
    return parser.parse_args()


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
                raise ValueError(f"{path}:{line_no}: each JSONL row must be an object")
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
            sample_id = row["id"]
            action = row["action"]
            if sample_id in labels:
                raise ValueError(f"Duplicate label id: {sample_id}")
            if action not in ACTIONS:
                raise ValueError(f"Unknown action {action!r} for id {sample_id}")
            labels[sample_id] = action
    return labels


def session_id(sample_id: str) -> str:
    return sample_id.rsplit("-step_", maxsplit=1)[0]


def safe_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def safe_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def current_prompt(sample: dict[str, Any]) -> str:
    value = sample.get("current_prompt", "")
    return value if isinstance(value, str) else str(value or "")


def serialize_context(sample: dict[str, Any], recent_events: int) -> str:
    """Preserve roles and include only recent events to limit stale-context noise."""
    parts = ["[CURRENT]", current_prompt(sample), "[CURRENT_REPEAT]", current_prompt(sample)]
    history = safe_list(sample.get("history"))[-recent_events:]
    for event in history:
        if not isinstance(event, dict):
            continue
        role = event.get("role")
        if role == "user":
            parts.extend(("[HISTORY_USER]", str(event.get("content", ""))))
        elif role == "assistant_action":
            name = str(event.get("name", "unknown"))
            args_text = json.dumps(
                event.get("args", {}), ensure_ascii=False, sort_keys=True
            )[:400]
            result = str(event.get("result_summary", ""))[:500]
            parts.extend((f"[HISTORY_ACTION={name}]", args_text, result))
    return "\n".join(parts)


def result_status(result_summary: str) -> str:
    lowered = result_summary.lower()
    if any(word in lowered for word in FAILURE_WORDS):
        return "failed"
    if any(word in lowered for word in SUCCESS_WORDS):
        return "success"
    return "none" if not lowered.strip() else "other"


def file_extension(path: str) -> str:
    name = PurePosixPath(path.replace("\\", "/")).name.lower()
    suffix = PurePosixPath(name).suffix
    if suffix:
        return suffix
    return name if name in {"dockerfile", "makefile"} else "<none>"


def metadata_features(sample: dict[str, Any]) -> dict[str, str | float]:
    meta = safe_dict(sample.get("session_meta"))
    workspace = safe_dict(meta.get("workspace"))
    history = [event for event in safe_list(sample.get("history")) if isinstance(event, dict)]
    prompt = current_prompt(sample)

    actions = [
        str(event.get("name", "unknown"))
        for event in history
        if event.get("role") == "assistant_action"
    ]
    users = [event for event in history if event.get("role") == "user"]
    action_counts = Counter(actions)

    action_events = [
        event for event in history if event.get("role") == "assistant_action"
    ]
    last_action_event = action_events[-1] if action_events else {}
    last_result = str(last_action_event.get("result_summary", ""))

    language_mix = safe_dict(workspace.get("language_mix"))
    numeric_language_mix = {
        str(language): float(value)
        for language, value in language_mix.items()
        if isinstance(value, (int, float))
    }
    primary_language = (
        max(numeric_language_mix, key=numeric_language_mix.get)
        if numeric_language_mix
        else "<none>"
    )

    open_files = [str(path) for path in safe_list(workspace.get("open_files"))]
    extension_counts = Counter(file_extension(path) for path in open_files)

    features: dict[str, str | float] = {
        "cat:user_tier": str(meta.get("user_tier", "<missing>")),
        "cat:language_pref": str(meta.get("language_pref", "<missing>")),
        "cat:last_ci_status": str(workspace.get("last_ci_status", "<missing>")),
        "cat:primary_language": primary_language,
        "cat:last_action": actions[-1] if actions else "<none>",
        "cat:prev_action_2": actions[-2] if len(actions) >= 2 else "<none>",
        "cat:last_result_status": result_status(last_result),
        "num:turn_index": float(meta.get("turn_index", 0) or 0),
        "num:elapsed_log1p": math.log1p(max(0.0, float(meta.get("elapsed_session_sec", 0) or 0))),
        "num:budget_log1p": math.log1p(max(0.0, float(meta.get("budget_tokens_remaining", 0) or 0))),
        "num:loc_log1p": math.log1p(max(0.0, float(workspace.get("loc", 0) or 0))),
        "num:git_dirty": float(bool(workspace.get("git_dirty", False))),
        "num:open_file_count": float(len(open_files)),
        "num:history_event_count": float(len(history)),
        "num:history_user_count": float(len(users)),
        "num:history_action_count": float(len(actions)),
        "num:prompt_chars": float(len(prompt)),
        "num:prompt_tokens": float(len(prompt.split())),
        "num:path_mentions": float(len(PATH_PATTERN.findall(prompt))),
        "num:question_marks": float(prompt.count("?")),
    }

    for action in ACTIONS:
        features[f"num:action_count:{action}"] = float(action_counts[action])
    for language, value in numeric_language_mix.items():
        features[f"num:language_mix:{language}"] = value
    for extension, count in extension_counts.items():
        features[f"num:open_ext:{extension}"] = float(count)
    return features


def prepare_training_data(
    data_dir: Path, limit: int | None
) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray]:
    samples = load_jsonl(data_dir / "train.jsonl", limit=limit)
    label_map = load_labels(data_dir / "train_labels.csv")
    ids = [str(sample.get("id", "")) for sample in samples]
    if any(not sample_id for sample_id in ids):
        raise ValueError("Every training row must have a non-empty id")
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate ids found in train.jsonl")
    missing = [sample_id for sample_id in ids if sample_id not in label_map]
    if missing:
        raise ValueError(f"Missing labels for {len(missing)} rows; first={missing[0]}")
    y = np.asarray([label_map[sample_id] for sample_id in ids])
    groups = np.asarray([session_id(sample_id) for sample_id in ids])
    return samples, y, groups


def make_text_vectorizer() -> FeatureUnion:
    return FeatureUnion(
        transformer_list=[
            (
                "word",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=80_000,
                    sublinear_tf=True,
                    dtype=np.float32,
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=2,
                    max_features=80_000,
                    sublinear_tf=True,
                    dtype=np.float32,
                ),
            ),
        ]
    )


def fit_feature_stack(
    samples: list[dict[str, Any]], args: argparse.Namespace
) -> tuple[dict[str, Any], np.ndarray]:
    contexts = [serialize_context(sample, args.recent_events) for sample in samples]
    text_vectorizer = make_text_vectorizer()
    sparse_text = text_vectorizer.fit_transform(contexts)

    max_components = min(sparse_text.shape[0] - 1, sparse_text.shape[1] - 1)
    n_components = min(args.svd_components, max_components)
    if n_components < 2:
        raise ValueError("Not enough rows/features for TruncatedSVD; increase --limit")
    svd = TruncatedSVD(
        n_components=n_components, n_iter=7, random_state=args.random_state
    )
    dense_text = svd.fit_transform(sparse_text).astype(np.float32, copy=False)

    metadata_vectorizer = DictVectorizer(sparse=False, dtype=np.float32)
    dense_meta = metadata_vectorizer.fit_transform(
        [metadata_features(sample) for sample in samples]
    )
    combined = np.hstack((dense_text, dense_meta)).astype(np.float32, copy=False)

    feature_stack = {
        "text_vectorizer": text_vectorizer,
        "svd": svd,
        "metadata_vectorizer": metadata_vectorizer,
        "recent_events": args.recent_events,
    }
    print(
        f"text_sparse_shape={sparse_text.shape}, svd_shape={dense_text.shape}, "
        f"metadata_shape={dense_meta.shape}, combined_shape={combined.shape}"
    )
    return feature_stack, combined


def transform_feature_stack(
    samples: list[dict[str, Any]], feature_stack: dict[str, Any]
) -> np.ndarray:
    contexts = [
        serialize_context(sample, feature_stack["recent_events"]) for sample in samples
    ]
    sparse_text = feature_stack["text_vectorizer"].transform(contexts)
    dense_text = feature_stack["svd"].transform(sparse_text).astype(
        np.float32, copy=False
    )
    dense_meta = feature_stack["metadata_vectorizer"].transform(
        [metadata_features(sample) for sample in samples]
    )
    return np.hstack((dense_text, dense_meta)).astype(np.float32, copy=False)


def make_classifier(args: argparse.Namespace) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=args.n_estimators,
        max_depth=None if args.max_depth <= 0 else args.max_depth,
        min_samples_leaf=args.min_samples_leaf,
        max_features="sqrt",
        class_weight="balanced_subsample",
        bootstrap=True,
        n_jobs=args.n_jobs,
        random_state=args.random_state,
        verbose=1,
    )


def print_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> None:
    print(f"accuracy={accuracy_score(y_true, y_pred):.6f}")
    print(f"macro_f1={f1_score(y_true, y_pred, average='macro'):.6f}")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=list(ACTIONS),
            digits=4,
            zero_division=0,
        )
    )


def validate(
    samples: list[dict[str, Any]],
    y: np.ndarray,
    groups: np.ndarray,
    args: argparse.Namespace,
) -> None:
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=args.valid_size, random_state=args.random_state
    )
    train_index, valid_index = next(splitter.split(samples, y, groups=groups))
    train_samples = [samples[index] for index in train_index]
    valid_samples = [samples[index] for index in valid_index]
    print(
        f"train_rows={len(train_index):,}, valid_rows={len(valid_index):,}, "
        f"train_sessions={len(set(groups[train_index])):,}, "
        f"valid_sessions={len(set(groups[valid_index])):,}"
    )

    feature_stack, x_train = fit_feature_stack(train_samples, args)
    x_valid = transform_feature_stack(valid_samples, feature_stack)
    classifier = make_classifier(args)
    classifier.fit(x_train, y[train_index])
    prediction = classifier.predict(x_valid)
    print_metrics(y[valid_index], prediction)


def predict_samples(
    samples: list[dict[str, Any]], artifact: dict[str, Any]
) -> np.ndarray:
    features = transform_feature_stack(samples, artifact["feature_stack"])
    return artifact["classifier"].predict(features)


def write_submission(
    artifact: dict[str, Any], data_dir: Path, output_path: Path
) -> None:
    test_path = data_dir / "test.jsonl"
    sample_path = data_dir / "sample_submission.csv"
    if not test_path.exists() or not sample_path.exists():
        print("Test/sample submission files were not found; skipping local prediction.")
        return

    test_samples = load_jsonl(test_path)
    test_ids = [str(sample.get("id", "")) for sample in test_samples]
    predictions = [str(value) for value in predict_samples(test_samples, artifact)]
    prediction_map = dict(zip(test_ids, predictions, strict=True))

    with sample_path.open(newline="", encoding="utf-8-sig") as file:
        sample_rows = list(csv.DictReader(file))
    sample_ids = [row["id"] for row in sample_rows]
    if len(test_ids) != len(set(test_ids)) or set(test_ids) != set(sample_ids):
        raise ValueError("test.jsonl and sample_submission.csv ids do not match exactly")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["id", "action"])
        writer.writeheader()
        for sample_id in sample_ids:
            writer.writerow({"id": sample_id, "action": prediction_map[sample_id]})
    print(f"submission_saved={output_path}")


def train_full(
    samples: list[dict[str, Any]], y: np.ndarray, args: argparse.Namespace
) -> None:
    feature_stack, features = fit_feature_stack(samples, args)
    classifier = make_classifier(args)
    classifier.fit(features, y)
    artifact = {
        "schema_version": 1,
        "experiment": "04_context_meta_svd_random_forest",
        "actions": ACTIONS,
        "feature_stack": feature_stack,
        "classifier": classifier,
    }
    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, args.model_out, compress=3)
    print(f"model_saved={args.model_out}")
    write_submission(artifact, args.data_dir, args.submission_out)


def main() -> None:
    args = parse_args()
    samples, y, groups = prepare_training_data(args.data_dir, args.limit)
    print(
        f"rows={len(samples):,}, sessions={len(set(groups)):,}, "
        f"classes={len(set(y))}"
    )
    if args.mode == "validate":
        validate(samples, y, groups, args)
    else:
        train_full(samples, y, args)


if __name__ == "__main__":
    main()
