"""Offline competition entrypoint for experiment 06."""

from pathlib import Path

from mdeberta_06_multimodal import write_submission


def main() -> None:
    base = Path(__file__).resolve().parent
    write_submission(
        model_dir=base / "model",
        data_dir=base / "data",
        output_path=base / "output" / "submission.csv",
        batch_size=8,
    )


if __name__ == "__main__":
    main()
