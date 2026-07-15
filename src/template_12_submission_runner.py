"""Fully offline experiment-12 template expert over model 11 + LR."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import joblib

from lr_05_context_tfidf import predict_proba_samples as lr_predict_proba
from mdeberta_06_multimodal import ACTIONS, load_jsonl
from mdeberta_11_cached_reuse import predict_probabilities
from template_12_transition_expert import predict_with_gate


def main() -> None:
    root = Path(__file__).resolve().parent
    model_root = root / "model"
    config = json.loads((model_root / "ensemble_config.json").read_text(encoding="utf-8"))
    samples = load_jsonl(root / "data" / "test.jsonl")
    transformer = predict_probabilities(
        samples,
        model_root / "base",
        model_root / "head",
        int(config.get("batch_size", 8)),
        config.get("correction_weight"),
    )
    lr_artifact = joblib.load(model_root / "lr.joblib")
    lr_probabilities = lr_predict_proba(samples, lr_artifact)
    transformer_weight = float(config["transformer_weight"])
    base_probabilities = (
        transformer_weight * transformer
        + (1.0 - transformer_weight) * lr_probabilities
    )
    template_artifact = joblib.load(model_root / "template.joblib")
    predictions, stats = predict_with_gate(
        samples, template_artifact, base_probabilities, str(config["gate_mode"])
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
        f"gate_mode={config['gate_mode']} overrides={stats['overrides']} "
        f"template_coverage={stats['coverage']:.4f}"
    )
    print("override_levels=" + json.dumps(stats["level_counts"], ensure_ascii=False))


if __name__ == "__main__":
    main()
