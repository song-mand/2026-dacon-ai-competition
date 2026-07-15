"""Competition inference entrypoint for experiment 03 or 04 artifacts.

The packaging script copies this file to ``script.py`` in the submission ZIP.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any

import joblib


REQUIRED_KEYS = ("id", "session_meta", "history", "current_prompt")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as file:
        for line_no, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                sample = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(sample, dict):
                raise ValueError(f"{path}:{line_no}: each row must be a JSON object")
            missing = [key for key in REQUIRED_KEYS if key not in sample]
            if missing:
                raise ValueError(f"{path}:{line_no}: missing fields {missing}")
            samples.append(sample)
    return samples


def predict(samples: list[dict[str, Any]], artifact: dict[str, Any]) -> list[str]:
    experiment = artifact.get("experiment")
    if experiment == "03_text_tfidf_svd_random_forest":
        texts = []
        for sample in samples:
            value = sample.get("current_prompt", "")
            texts.append(value if isinstance(value, str) else str(value or ""))
        raw_predictions = artifact["model"].predict(texts)
    elif experiment == "04_context_meta_svd_random_forest":
        # This module is included only in the experiment-04 submission ZIP.
        from rf_04_context_meta import predict_samples

        raw_predictions = predict_samples(samples, artifact)
    elif experiment == "05_context_tfidf_logistic_regression":
        # Experiment 05 keeps sparse TF-IDF features and removes SVD/RF.
        from lr_05_context_tfidf import predict_samples

        raw_predictions = predict_samples(samples, artifact)
    else:
        raise ValueError(f"Unsupported model artifact: experiment={experiment!r}")

    predictions = [str(value) for value in raw_predictions]
    allowed_actions = set(artifact.get("actions", ()))
    invalid = sorted(set(predictions) - allowed_actions)
    if invalid:
        raise ValueError(f"Model produced invalid actions: {invalid}")
    return predictions


def write_submission(
    path: Path,
    sample_submission_path: Path,
    test_ids: list[str],
    predictions: list[str],
) -> None:
    if len(test_ids) != len(predictions):
        raise ValueError("Prediction count does not match test row count")
    if len(test_ids) != len(set(test_ids)):
        raise ValueError("Duplicate ids found in test.jsonl")
    prediction_map = dict(zip(test_ids, predictions, strict=True))

    with sample_submission_path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != ["id", "action"]:
            raise ValueError(f"Unexpected submission columns: {reader.fieldnames}")
        sample_rows = list(reader)

    sample_ids = [row["id"] for row in sample_rows]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("Duplicate ids found in sample_submission.csv")
    if set(sample_ids) != set(test_ids):
        missing = sorted(set(sample_ids) - set(test_ids))[:3]
        extra = sorted(set(test_ids) - set(sample_ids))[:3]
        raise ValueError(f"Test/submission id mismatch: missing={missing}, extra={extra}")

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["id", "action"])
        writer.writeheader()
        for sample_id in sample_ids:
            writer.writerow({"id": sample_id, "action": prediction_map[sample_id]})


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    data_dir = Path(os.environ.get("DATA_DIR", base_dir / "data"))
    output_dir = Path(os.environ.get("OUTPUT_DIR", base_dir / "output"))
    model_path = Path(
        os.environ.get("MODEL_PATH", base_dir / "model" / "model.joblib")
    )

    test_path = data_dir / "test.jsonl"
    sample_submission_path = data_dir / "sample_submission.csv"
    output_path = output_dir / "submission.csv"

    print(f"Loading model: {model_path}")
    artifact = joblib.load(model_path)
    samples = load_jsonl(test_path)
    test_ids = [str(sample["id"]) for sample in samples]
    print(f"Predicting rows: {len(samples):,}")
    predictions = predict(samples, artifact)
    write_submission(
        output_path, sample_submission_path, test_ids, predictions
    )
    print(f"Saved: {output_path} ({len(predictions):,} rows)")


if __name__ == "__main__":
    main()
