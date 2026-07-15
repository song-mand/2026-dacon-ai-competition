"""Fully offline experiment-09 hierarchical Transformer + LR ensemble."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import joblib
import numpy as np

from lr_05_context_tfidf import predict_proba_samples as lr_predict_proba
from mdeberta_06_multimodal import ACTIONS, load_jsonl
from mdeberta_09_hierarchical_transition import predict_probabilities


def main() -> None:
    base = Path(__file__).resolve().parent
    model_root = base / "model"
    config = json.loads(
        (model_root / "ensemble_config.json").read_text(encoding="utf-8")
    )
    transformer_weight = float(config["transformer_weight"])
    if not 0.0 <= transformer_weight <= 1.0:
        raise ValueError("transformer_weight must be between 0 and 1")

    samples = load_jsonl(base / "data" / "test.jsonl")
    test_ids = [str(sample.get("id", "")) for sample in samples]
    transformer_probabilities = predict_probabilities(
        samples,
        model_root / "transformer",
        int(config.get("transformer_batch_size", 4)),
    )
    lr_artifact = joblib.load(model_root / "lr.joblib")
    lr_probabilities = lr_predict_proba(samples, lr_artifact)
    probabilities = (
        transformer_weight * transformer_probabilities
        + (1.0 - transformer_weight) * lr_probabilities
    )
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    predictions = [ACTIONS[index] for index in probabilities.argmax(axis=1)]
    prediction_map = dict(zip(test_ids, predictions, strict=True))

    with (base / "data" / "sample_submission.csv").open(
        newline="", encoding="utf-8-sig"
    ) as file:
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
        f"transformer_weight={transformer_weight:.3f} metric=macro_f1"
    )


if __name__ == "__main__":
    main()
