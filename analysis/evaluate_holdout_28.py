"""Evaluate a saved mDeBERTa artifact on the fixed experiment-28 holdout."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader

from mdeberta_06_multimodal import (
    ACTIONS,
    ACTION_TO_LABEL,
    ActionDataset,
    batch_to_device,
    load_artifact,
    load_jsonl,
    load_labels,
    make_collate,
    model_inputs,
    unpack_model_output,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("./data"))
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--validation-ids", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    requested = {
        line.strip()
        for line in args.validation_ids.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    all_samples = load_jsonl(args.data_dir / "train.jsonl")
    samples = [sample for sample in all_samples if str(sample.get("id", "")) in requested]
    label_map = load_labels(args.data_dir / "train_labels.csv")
    ids = [str(sample.get("id", "")) for sample in samples]
    labels = np.asarray([ACTION_TO_LABEL[label_map[sample_id]] for sample_id in ids])
    if len(samples) != len(requested):
        raise ValueError("Validation manifest and data row count mismatch")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, config = load_artifact(args.artifact, device)
    loader = DataLoader(
        ActionDataset(samples, None, config["feature_config"]),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
        collate_fn=make_collate(tokenizer, int(config["max_length"])),
    )
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            batch = batch_to_device(batch, device)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                output = model(**model_inputs(batch))
            logits, _ = unpack_model_output(output)
            chunks.append(logits.float().cpu().numpy())
    logits = np.concatenate(chunks)
    predictions = logits.argmax(axis=1)
    macro = float(
        f1_score(
            labels,
            predictions,
            labels=np.arange(len(ACTIONS)),
            average="macro",
            zero_division=0,
        )
    )
    matrix = confusion_matrix(labels, predictions, labels=np.arange(len(ACTIONS)))
    confusions: list[dict[str, object]] = []
    for true_index, predicted_index in np.ndindex(matrix.shape):
        if true_index != predicted_index and matrix[true_index, predicted_index] > 0:
            confusions.append(
                {
                    "true": ACTIONS[true_index],
                    "predicted": ACTIONS[predicted_index],
                    "count": int(matrix[true_index, predicted_index]),
                }
            )
    confusions.sort(key=lambda row: int(row["count"]), reverse=True)
    report = classification_report(
        labels,
        predictions,
        labels=np.arange(len(ACTIONS)),
        target_names=ACTIONS,
        output_dict=True,
        zero_division=0,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.output_dir / "logits.npy", logits.astype(np.float32))
    (args.output_dir / "ids.json").write_text(
        json.dumps(ids, ensure_ascii=False), encoding="utf-8"
    )
    result = {
        "artifact": str(args.artifact),
        "rows": len(samples),
        "macro_f1": macro,
        "accuracy": float((labels == predictions).mean()),
        "classification_report": report,
        "top_confusions": confusions[:40],
    }
    (args.output_dir / "report.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"holdout_artifact={args.artifact} rows={len(samples):,} "
        f"accuracy={result['accuracy']:.6f} macro_f1={macro:.6f}"
    )
    print("top_confusions=")
    for row in confusions[:20]:
        print(f"  {row['true']:18s} -> {row['predicted']:18s} count={row['count']:4d}")
    print(f"evaluation_saved={args.output_dir}")


if __name__ == "__main__":
    main()
