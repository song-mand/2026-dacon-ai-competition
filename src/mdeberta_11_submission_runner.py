"""Fully offline experiment-11 cached-head + LR submission runner."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import joblib

from lr_05_context_tfidf import predict_proba_samples as lr_predict_proba
from mdeberta_06_multimodal import ACTIONS, load_jsonl
from mdeberta_11_cached_reuse import predict_probabilities


def main() -> None:
    root = Path(__file__).resolve().parent
    model_root = root / "model"
    config = json.loads((model_root / "ensemble_config.json").read_text(encoding="utf-8"))
    transformer_weight = float(config["transformer_weight"])
    samples = load_jsonl(root / "data" / "test.jsonl")
    transformer_probabilities = predict_probabilities(
        samples,
        model_root / "base",
        model_root / "head",
        int(config.get("batch_size", 8)),
        config.get("correction_weight"),
    )
    lr_artifact = joblib.load(model_root / "lr.joblib")
    lr_probabilities = lr_predict_proba(samples, lr_artifact)
    probabilities = (
        transformer_weight * transformer_probabilities
        + (1.0 - transformer_weight) * lr_probabilities
    )
    prediction_map = {
        str(sample.get("id", "")): ACTIONS[index]
        for sample, index in zip(samples, probabilities.argmax(axis=1), strict=True)
    }
    with (root / "data" / "sample_submission.csv").open(
        newline="", encoding="utf-8-sig"
    ) as file:
        rows = list(csv.DictReader(file))
    output_path = root / "output" / "submission.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["id", "action"])
        writer.writeheader()
        for row in rows:
            writer.writerow({"id": row["id"], "action": prediction_map[row["id"]]})
    print(
        f"submission_saved={output_path} rows={len(rows):,} "
        f"transformer_weight={transformer_weight:.3f}"
    )


if __name__ == "__main__":
    main()
