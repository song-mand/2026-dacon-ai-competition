"""Fully offline experiment-24 submission runner."""

from argparse import Namespace
from pathlib import Path

from hierarchical_specialists_24 import write_submission


def main() -> None:
    root = Path(__file__).resolve().parent
    args = Namespace(
        data_dir=root / "data",
        base_model_dir=root / "model" / "base",
        head_dir=root / "model" / "head",
        base21_model=root / "model" / "base21.joblib",
        model_out=root / "model" / "specialists.joblib",
        submission_out=root / "output" / "submission.csv",
        extract_batch_size=8,
        inference_batch_size=2048,
    )
    write_submission(args)


if __name__ == "__main__":
    main()
