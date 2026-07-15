"""Fully offline experiment-27 submission runner."""

from argparse import Namespace
from pathlib import Path

from galt_action_graph_27 import write_submission


def main() -> None:
    root = Path(__file__).resolve().parent
    args = Namespace(
        data_dir=root / "data",
        base_model_dir=root / "model" / "base",
        head_dir=root / "model" / "head",
        attention_model_path=root / "model" / "attention_ensemble.joblib",
        model_out=root / "model" / "galt_ensemble.joblib",
        submission_out=root / "output" / "submission.csv",
        extract_batch_size=8,
        current_extract_batch_size=16,
        inference_batch_size=2048,
    )
    write_submission(args)


if __name__ == "__main__":
    main()
