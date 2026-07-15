"""Offline evaluation entry point for FAST-30."""
from __future__ import annotations

import os
from pathlib import Path

import torch

from model30_field_aware import write_submission


def main() -> None:
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    torch.set_num_threads(min(3, os.cpu_count() or 1))
    write_submission(
        model_dir=Path("./model"),
        data_dir=Path("./data"),
        output_path=Path("./output/submission.csv"),
        batch_size=int(os.environ.get("MODEL30_BATCH_SIZE", "32")),
        num_workers=0,
    )


if __name__ == "__main__":
    main()
