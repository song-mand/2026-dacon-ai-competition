"""Fully offline experiment-19 fusion pair-MLP submission runner."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import joblib

from fusion_reranker_19 import apply_full_models, predict_views
from mdeberta_06_multimodal import ACTIONS, load_jsonl


def main() -> None:
    root = Path(__file__).resolve().parent
    model_root = root / "model"
    config = json.loads(
        (model_root / "inference_config.json").read_text(encoding="utf-8")
    )
    artifact = joblib.load(model_root / "reranker.joblib")
    if not artifact.get("approved", False) and not config.get(
        "allow_unapproved", False
    ):
        raise RuntimeError("Experiment 19 did not pass its OOF quality gate")
    if not artifact.get("trained_on_full", False):
        raise RuntimeError("Experiment 19 was not trained on all rows")
    validated_correction = artifact.get("settings", {}).get(
        "correction_weight_override"
    )
    if validated_correction != config.get("correction_weight"):
        raise RuntimeError("Correction weight changed after OOF validation")
    samples = load_jsonl(root / "data" / "test.jsonl")
    fusion, base_probabilities = predict_views(
        samples,
        model_root / "base",
        model_root / "head",
        int(config.get("transformer_batch_size", 8)),
        config.get("correction_weight"),
    )
    predictions, stats = apply_full_models(
        fusion,
        base_probabilities,
        artifact,
        int(config.get("pair_batch_size", 4096)),
    )
    mapping = {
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
            writer.writerow({"id": row["id"], "action": mapping[row["id"]]})
    print(
        f"submission_saved={output_path} rows={len(rows):,} "
        f"overrides={stats['overrides']} override_rate={stats['override_rate']:.4f}"
    )
    print(f"pair_counts={json.dumps(stats['pair_counts'], ensure_ascii=False)}")


if __name__ == "__main__":
    main()
