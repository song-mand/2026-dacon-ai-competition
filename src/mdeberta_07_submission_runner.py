"""Fully offline experiment-07 mDeBERTa + Logistic Regression ensemble."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import joblib
import numpy as np

from lr_05_context_tfidf import predict_proba_samples as lr_predict_proba
from mdeberta_06_multimodal import (
    ACTIONS,
    ACTION_TO_GROUP,
    load_jsonl,
    predict_probabilities_with_groups,
)


def main() -> None:
    base = Path(__file__).resolve().parent
    model_root = base / "model"
    config = json.loads(
        (model_root / "ensemble_config.json").read_text(encoding="utf-8")
    )
    transformer_weight = float(config["transformer_weight"])
    group_inference_weight = float(config.get("group_inference_weight", 0.0))
    if not 0.0 <= transformer_weight <= 1.0:
        raise ValueError("transformer_weight must be between 0 and 1")
    if group_inference_weight < 0.0:
        raise ValueError("group_inference_weight must be non-negative")

    samples = load_jsonl(base / "data" / "test.jsonl")
    test_ids = [str(sample.get("id", "")) for sample in samples]
    transformer_probabilities, group_probabilities = predict_probabilities_with_groups(
        samples,
        model_root / "transformer",
        batch_size=int(config.get("transformer_batch_size", 8)),
    )
    if group_inference_weight > 0:
        if group_probabilities is None:
            raise ValueError("Transformer artifact has no auxiliary group head")
        action_group_columns = np.asarray(
            [ACTION_TO_GROUP[action] for action in ACTIONS], dtype=np.int64
        )
        group_support = group_probabilities[:, action_group_columns]
        transformer_probabilities = transformer_probabilities * np.power(
            np.clip(group_support, 1e-8, 1.0), group_inference_weight
        )
        transformer_probabilities /= transformer_probabilities.sum(
            axis=1, keepdims=True
        )
    lr_artifact = joblib.load(model_root / "lr.joblib")
    lr_probabilities = lr_predict_proba(samples, lr_artifact)
    probabilities = (
        transformer_weight * transformer_probabilities
        + (1.0 - transformer_weight) * lr_probabilities
    )
    predictions = [ACTIONS[index] for index in probabilities.argmax(axis=1)]
    prediction_map = dict(zip(test_ids, predictions, strict=True))

    sample_path = base / "data" / "sample_submission.csv"
    with sample_path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != ["id", "action"]:
            raise ValueError(f"Unexpected submission columns: {reader.fieldnames}")
        sample_rows = list(reader)
    sample_ids = [row["id"] for row in sample_rows]
    if len(test_ids) != len(set(test_ids)) or set(test_ids) != set(sample_ids):
        raise ValueError("test.jsonl and sample_submission.csv ids do not match")

    output_path = base / "output" / "submission.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["id", "action"])
        writer.writeheader()
        for sample_id in sample_ids:
            writer.writerow({"id": sample_id, "action": prediction_map[sample_id]})
    print(
        f"submission_saved={output_path} rows={len(sample_ids):,} "
        f"transformer_weight={transformer_weight:.3f} "
        f"group_inference_weight={group_inference_weight:.3f}"
    )


if __name__ == "__main__":
    main()
