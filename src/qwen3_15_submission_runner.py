"""Fully offline submission runner for experiment 15."""

from __future__ import annotations

import csv
from pathlib import Path

from qwen3_15_lora_prototype import ACTIONS, load_jsonl, predict_probabilities


def main() -> None:
    base = Path(__file__).resolve().parent
    samples = load_jsonl(base / "data" / "test.jsonl")
    probabilities = predict_probabilities(
        samples,
        base / "model" / "base",
        base / "model" / "classifier",
        batch_size=8,
        precision="fp16",
    )
    predictions = [ACTIONS[index] for index in probabilities.argmax(axis=1)]
    prediction_map = {
        str(sample.get("id", "")): prediction
        for sample, prediction in zip(samples, predictions, strict=True)
    }

    with (base / "data" / "sample_submission.csv").open(
        newline="", encoding="utf-8-sig"
    ) as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != ["id", "action"]:
            raise ValueError(f"Unexpected submission columns: {reader.fieldnames}")
        rows = list(reader)
    sample_ids = [row["id"] for row in rows]
    if set(sample_ids) != set(prediction_map) or len(sample_ids) != len(prediction_map):
        raise ValueError("test.jsonl and sample_submission.csv ids do not match")

    output_path = base / "output" / "submission.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["id", "action"])
        writer.writeheader()
        for sample_id in sample_ids:
            writer.writerow({"id": sample_id, "action": prediction_map[sample_id]})
    print(f"submission_saved={output_path} rows={len(rows):,} model=qwen3_15")


if __name__ == "__main__":
    main()
