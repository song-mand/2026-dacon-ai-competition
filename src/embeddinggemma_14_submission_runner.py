"""Offline EmbeddingGemma + mDeBERTa-13 + Logistic Regression ensemble."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import joblib
import numpy as np

from embeddinggemma_14_semantic import predict_probabilities as semantic_predict
from lr_05_context_tfidf import predict_proba_samples as lr_predict
from mdeberta_06_multimodal import ACTIONS, load_jsonl, predict_probabilities as mdeberta_predict


def main() -> None:
    base = Path(__file__).resolve().parent
    model_root = base / "model"
    config = json.loads(
        (model_root / "ensemble_config.json").read_text(encoding="utf-8")
    )
    weights = {
        "embeddinggemma": float(config["embeddinggemma_weight"]),
        "mdeberta": float(config["mdeberta_weight"]),
        "lr": float(config["lr_weight"]),
    }
    if any(value < 0.0 for value in weights.values()) or not np.isclose(
        sum(weights.values()), 1.0, atol=1e-6
    ):
        raise ValueError(f"Ensemble weights must be non-negative and sum to 1: {weights}")

    samples = load_jsonl(base / "data" / "test.jsonl")
    test_ids = [str(sample.get("id", "")) for sample in samples]

    # Run the two neural encoders sequentially so they never need to coexist in
    # GPU memory.  semantic_predict releases EmbeddingGemma before returning.
    semantic_probabilities = semantic_predict(
        samples,
        model_root / "embedding_encoder",
        model_root / "embedding_head",
        extract_batch_size=int(config.get("embedding_batch_size", 32)),
        head_batch_size=int(config.get("head_batch_size", 2048)),
        precision=str(config.get("embedding_precision", "auto")),
    )
    mdeberta_probabilities = mdeberta_predict(
        samples,
        model_root / "mdeberta",
        batch_size=int(config.get("mdeberta_batch_size", 8)),
    )
    lr_artifact = joblib.load(model_root / "lr.joblib")
    lr_probabilities = lr_predict(samples, lr_artifact)
    probabilities = (
        weights["embeddinggemma"] * semantic_probabilities
        + weights["mdeberta"] * mdeberta_probabilities
        + weights["lr"] * lr_probabilities
    )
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
        f"embeddinggemma_weight={weights['embeddinggemma']:.3f} "
        f"mdeberta_weight={weights['mdeberta']:.3f} lr_weight={weights['lr']:.3f}"
    )


if __name__ == "__main__":
    main()
