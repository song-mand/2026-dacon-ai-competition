"""Fully offline submission entry point for frozen experiment 28."""

from __future__ import annotations

import csv
from pathlib import Path

from mdeberta_06_multimodal import ACTIONS, load_jsonl
from mdeberta_11_cached_reuse import predict_probabilities


def main() -> None:
    root = Path(__file__).resolve().parent
    data_dir = root / "data"
    model_dir = root / "model"

    samples = load_jsonl(data_dir / "test.jsonl")
    test_ids = [str(sample.get("id", "")) for sample in samples]
    if not test_ids or any(not sample_id for sample_id in test_ids):
        raise ValueError("test.jsonl contains no rows or an empty id")
    if len(test_ids) != len(set(test_ids)):
        raise ValueError("Duplicate ids found in test.jsonl")

    probabilities = predict_probabilities(
        samples=samples,
        base_model_dir=model_dir / "base",
        head_dir=model_dir / "head",
        batch_size=8,
    )
    prediction_map = {
        sample_id: ACTIONS[int(class_index)]
        for sample_id, class_index in zip(
            test_ids, probabilities.argmax(axis=1), strict=True
        )
    }

    with (data_dir / "sample_submission.csv").open(
        newline="", encoding="utf-8-sig"
    ) as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != ["id", "action"]:
            raise ValueError(f"Unexpected submission columns: {reader.fieldnames}")
        rows = list(reader)
    sample_ids = [row["id"] for row in rows]
    if len(sample_ids) != len(set(sample_ids)) or set(sample_ids) != set(test_ids):
        raise ValueError("test.jsonl and sample_submission.csv ids do not match")

    output_path = root / "output" / "submission.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["id", "action"])
        writer.writeheader()
        for sample_id in sample_ids:
            writer.writerow({"id": sample_id, "action": prediction_map[sample_id]})
    print(f"submission_saved={output_path} rows={len(rows):,} model=28_honest_e3")


if __name__ == "__main__":
    main()

