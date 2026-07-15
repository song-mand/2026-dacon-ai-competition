"""Offline experiment-29 submission entry point."""

from pathlib import Path

from mdeberta_29_label_graph import write_submission


def main() -> None:
    root = Path(__file__).resolve().parent
    write_submission(
        model_dir=root / "model",
        data_dir=root / "data",
        output_path=root / "output" / "submission.csv",
        batch_size=16,
    )


if __name__ == "__main__":
    main()

