"""Evaluate a cached residual head on the untouched final-eval half."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from sklearn.metrics import classification_report, f1_score

from mdeberta_06_multimodal import ACTIONS, load_jsonl
from mdeberta_11_cached_reuse import cached_loader, collect_head_logits, load_head


def score(labels: np.ndarray, predictions: np.ndarray) -> float:
    return float(
        f1_score(
            labels,
            predictions,
            labels=np.arange(len(ACTIONS)),
            average="macro",
            zero_division=0,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("./data"))
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--head-dir", type=Path, required=True)
    parser.add_argument("--eval-ids", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=2048)
    args = parser.parse_args()

    samples = load_jsonl(args.data_dir / "train.jsonl")
    sample_ids = [str(sample.get("id", "")) for sample in samples]
    requested = {
        line.strip()
        for line in args.eval_ids.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    rows = np.asarray(
        [index for index, sample_id in enumerate(sample_ids) if sample_id in requested],
        dtype=np.int64,
    )
    if len(rows) != len(requested):
        raise ValueError("Final-eval manifest row mismatch")
    cached = load_file(args.cache, device="cpu")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, config = load_head(args.head_dir, device)
    loader = cached_loader(
        cached["fusion"], cached["base_logits"], cached["labels"].long(),
        rows, args.batch_size, False,
    )
    head_logits, base_logits, labels = collect_head_logits(model, loader, device)
    weight = float(config.get("correction_weight", 1.0))
    bias = np.asarray(config.get("class_bias", [0.0] * len(ACTIONS)), dtype=np.float32)
    corrected = base_logits + weight * (head_logits - base_logits) + bias[None, :]
    base_predictions = base_logits.argmax(axis=1)
    predictions = corrected.argmax(axis=1)
    base_macro = score(labels, base_predictions)
    final_macro = score(labels, predictions)
    print(
        f"final_eval rows={len(rows):,} base_macro_f1={base_macro:.6f} "
        f"head_macro_f1={final_macro:.6f} delta={final_macro-base_macro:+.6f} "
        f"changes={(base_predictions != predictions).sum():,}"
    )
    print(
        classification_report(
            labels,
            predictions,
            labels=np.arange(len(ACTIONS)),
            target_names=ACTIONS,
            digits=4,
            zero_division=0,
        )
    )


if __name__ == "__main__":
    main()
