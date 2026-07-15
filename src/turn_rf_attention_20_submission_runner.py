"""Fully offline experiment-20 submission runner."""

from pathlib import Path

from turn_rf_attention_20 import write_submission


def main() -> None:
    root = Path(__file__).resolve().parent
    write_submission(
        root / "model",
        root / "data",
        root / "output" / "submission.csv",
        batch_size=8,
    )


if __name__ == "__main__":
    main()
