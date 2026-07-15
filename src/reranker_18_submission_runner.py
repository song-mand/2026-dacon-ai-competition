"""Fully offline experiment-18 conditional reranker submission runner."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import joblib

from mdeberta_06_multimodal import ACTIONS, load_jsonl
from mdeberta_11_cached_reuse import predict_probabilities
from reranker_18_conditional import predict_with_reranker, sha256_file


def main() -> None:
    root = Path(__file__).resolve().parent
    model_root = root / "model"
    config = json.loads(
        (model_root / "inference_config.json").read_text(encoding="utf-8")
    )
    samples = load_jsonl(root / "data" / "test.jsonl")
    reranker = joblib.load(model_root / "reranker.joblib")
    if not reranker.get("approved", False):
        raise RuntimeError("Packaged reranker did not pass its quality gate")
    if not reranker.get("trained_on_full", False):
        raise RuntimeError("Packaged reranker was not refitted on all training rows")
    validated_correction = reranker.get("settings", {}).get(
        "correction_weight_override"
    )
    if validated_correction != config.get("correction_weight"):
        raise RuntimeError(
            "Packaged correction weight differs from reranker validation"
        )
    lr_path = model_root / "lr.joblib"
    if sha256_file(lr_path) != reranker["feature_artifact_sha256"]:
        raise RuntimeError("Packaged LR feature artifact fingerprint mismatch")
    feature_artifact = joblib.load(lr_path)
    base_probabilities = predict_probabilities(
        samples,
        model_root / "base",
        model_root / "head",
        int(config.get("batch_size", 8)),
        config.get("correction_weight"),
    )
    predictions, stats = predict_with_reranker(
        samples, reranker, base_probabilities, feature_artifact
    )
    prediction_map = {
        str(sample.get("id", "")): ACTIONS[int(prediction)]
        for sample, prediction in zip(samples, predictions, strict=True)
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
        f"overrides={stats['overrides']} override_rate={stats['override_rate']:.4f}"
    )
    print(f"pair_counts={json.dumps(stats['pair_counts'], ensure_ascii=False)}")


if __name__ == "__main__":
    main()
