"""Experiment 03: current prompt TF-IDF -> TruncatedSVD -> Random Forest.

Examples
--------
Validate with a session-level split::

    python src/rf_03_text_svd.py --data-dir ./data --mode validate

Fit all training rows, save the model, and create a local sample submission::

    python src/rf_03_text_svd.py --data-dir ./data --mode train-full

The five-row test file distributed with the competition is only a format sample.
It must not be used for model selection.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import FeatureUnion, Pipeline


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("./data"))
    parser.add_argument(
        "--mode", choices=("validate", "train-full"), default="validate"
    )
    parser.add_argument(
        "--model-out", type=Path, default=Path("./artifacts/rf_03_text_svd.joblib")
    )
    parser.add_argument(
        "--submission-out",
        type=Path,
        default=Path("./output/rf_03_submission.csv"),
    )
    parser.add_argument("--valid-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--svd-components", type=int, default=256)
    parser.add_argument("--n-estimators", type=int, default=500)
    parser.add_argument("--max-depth", type=int, default=35)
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


def current_prompts(samples: list[dict[str, Any]]) -> list[str]:
    texts: list[str] = []
    for sample in samples:
        value = sample.get("current_prompt", "")
        texts.append(value if isinstance(value, str) else str(value or ""))
    return texts


def make_model(args: argparse.Namespace) -> Pipeline:
    text_features = FeatureUnion(
        transformer_list=[
            (
                "word",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=60_000,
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
                    max_features=60_000,
                    sublinear_tf=True,
                    dtype=np.float32,
                ),
            ),
        ]
    )

    forest = RandomForestClassifier(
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

    return Pipeline(
        steps=[
            ("tfidf", text_features),
            (
                "svd",
                TruncatedSVD(
                    n_components=args.svd_components,
                    n_iter=7,
                    random_state=args.random_state,
                ),
            ),
            ("classifier", forest),
        ]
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
    model = make_model(args)
    model.fit(current_prompts(train_samples), y[train_index])
    prediction = model.predict(current_prompts(valid_samples))
    print_metrics(y[valid_index], prediction)


def write_submission(
    model: Pipeline, data_dir: Path, output_path: Path
) -> None:
    test_path = data_dir / "test.jsonl"
    sample_path = data_dir / "sample_submission.csv"
    if not test_path.exists() or not sample_path.exists():
        print("Test/sample submission files were not found; skipping local prediction.")
        return

    test_samples = load_jsonl(test_path)
    test_ids = [str(sample.get("id", "")) for sample in test_samples]
    predictions = [str(value) for value in model.predict(current_prompts(test_samples))]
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
    model = make_model(args)
    model.fit(current_prompts(samples), y)

    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "schema_version": 1,
        "experiment": "03_text_tfidf_svd_random_forest",
        "actions": ACTIONS,
        "model": model,
    }
    joblib.dump(artifact, args.model_out, compress=3)
    print(f"model_saved={args.model_out}")
    write_submission(model, args.data_dir, args.submission_out)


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
