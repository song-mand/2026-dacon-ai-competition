"""Experiment 05: context TF-IDF + metadata -> Logistic Regression.

Unlike experiment 04, this model does not use TruncatedSVD. The classifier sees
the original sparse word/character TF-IDF features, which preserves small but
class-discriminative tokens such as test, lint, build, grep, and file paths.

Examples::

    python src/lr_05_context_tfidf.py --data-dir ./data --mode validate
    python src/lr_05_context_tfidf.py --data-dir ./data --mode train-full
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy import sparse
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import MaxAbsScaler

from rf_04_context_meta import (
    ACTIONS,
    load_jsonl,
    load_labels,
    metadata_features,
    serialize_context,
    session_id,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("./data"))
    parser.add_argument(
        "--mode", choices=("validate", "train-full"), default="validate"
    )
    parser.add_argument(
        "--model-out",
        type=Path,
        default=Path("./artifacts/lr_05_context_tfidf.joblib"),
    )
    parser.add_argument(
        "--submission-out",
        type=Path,
        default=Path("./output/lr_05_submission.csv"),
    )
    parser.add_argument("--recent-events", type=int, default=6)
    parser.add_argument("--valid-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--c", type=float, default=2.0)
    parser.add_argument("--max-iter", type=int, default=500)
    parser.add_argument("--tol", type=float, default=1e-4)
    parser.add_argument("--solver", choices=("lbfgs", "saga"), default="lbfgs")
    parser.add_argument(
        "--class-weight", choices=("none", "balanced"), default="balanced"
    )
    parser.add_argument(
        "--meta-weight",
        type=float,
        default=1.0,
        help="Multiplier applied to scaled metadata features.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Read only the first N training rows for a quick smoke test.",
    )
    return parser.parse_args()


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
) -> tuple[dict[str, Any], sparse.csr_matrix]:
    contexts = [serialize_context(sample, args.recent_events) for sample in samples]
    text_vectorizer = make_text_vectorizer()
    text_matrix = text_vectorizer.fit_transform(contexts).tocsr()

    metadata_vectorizer = DictVectorizer(sparse=True, dtype=np.float32)
    metadata_matrix = metadata_vectorizer.fit_transform(
        [metadata_features(sample) for sample in samples]
    ).tocsr()
    metadata_scaler = MaxAbsScaler(copy=False)
    metadata_matrix = metadata_scaler.fit_transform(metadata_matrix).tocsr()
    if args.meta_weight != 1.0:
        metadata_matrix = metadata_matrix.multiply(args.meta_weight).tocsr()

    combined = sparse.hstack(
        (text_matrix, metadata_matrix), format="csr", dtype=np.float32
    )
    feature_stack = {
        "text_vectorizer": text_vectorizer,
        "metadata_vectorizer": metadata_vectorizer,
        "metadata_scaler": metadata_scaler,
        "recent_events": args.recent_events,
        "meta_weight": args.meta_weight,
    }
    print(
        f"text_shape={text_matrix.shape}, metadata_shape={metadata_matrix.shape}, "
        f"combined_shape={combined.shape}, nnz={combined.nnz:,}"
    )
    return feature_stack, combined


def transform_feature_stack(
    samples: list[dict[str, Any]], feature_stack: dict[str, Any]
) -> sparse.csr_matrix:
    contexts = [
        serialize_context(sample, feature_stack["recent_events"]) for sample in samples
    ]
    text_matrix = feature_stack["text_vectorizer"].transform(contexts).tocsr()
    metadata_matrix = feature_stack["metadata_vectorizer"].transform(
        [metadata_features(sample) for sample in samples]
    )
    metadata_matrix = feature_stack["metadata_scaler"].transform(
        metadata_matrix
    ).tocsr()
    meta_weight = float(feature_stack.get("meta_weight", 1.0))
    if meta_weight != 1.0:
        metadata_matrix = metadata_matrix.multiply(meta_weight).tocsr()
    return sparse.hstack(
        (text_matrix, metadata_matrix), format="csr", dtype=np.float32
    )


def make_classifier(args: argparse.Namespace) -> LogisticRegression:
    class_weight = None if args.class_weight == "none" else "balanced"
    return LogisticRegression(
        C=args.c,
        class_weight=class_weight,
        solver=args.solver,
        max_iter=args.max_iter,
        tol=args.tol,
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
    print(f"classifier_iterations={np.asarray(classifier.n_iter_).tolist()}")
    prediction = classifier.predict(x_valid)
    print_metrics(y[valid_index], prediction)


def predict_samples(
    samples: list[dict[str, Any]], artifact: dict[str, Any]
) -> np.ndarray:
    features = transform_feature_stack(samples, artifact["feature_stack"])
    return artifact["classifier"].predict(features)


def predict_proba_samples(
    samples: list[dict[str, Any]], artifact: dict[str, Any]
) -> np.ndarray:
    """Return probabilities in the canonical ACTIONS order."""
    features = transform_feature_stack(samples, artifact["feature_stack"])
    classifier = artifact["classifier"]
    raw_probabilities = classifier.predict_proba(features)
    class_to_column = {
        str(class_name): index for index, class_name in enumerate(classifier.classes_)
    }
    return np.column_stack(
        [raw_probabilities[:, class_to_column[action]] for action in ACTIONS]
    )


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
        reader = csv.DictReader(file)
        if reader.fieldnames != ["id", "action"]:
            raise ValueError(f"Unexpected submission columns: {reader.fieldnames}")
        sample_rows = list(reader)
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
    print(f"classifier_iterations={np.asarray(classifier.n_iter_).tolist()}")
    artifact = {
        "schema_version": 1,
        "experiment": "05_context_tfidf_logistic_regression",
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
