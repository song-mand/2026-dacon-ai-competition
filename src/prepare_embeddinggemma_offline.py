"""Create and verify an offline EmbeddingGemma snapshot.

The source directory is a one-time Hugging Face snapshot.  The output is a
self-contained SentenceTransformers directory suitable for the submission
ZIP.  BF16 roughly halves the 1.2 GB F32 checkpoint while remaining a format
officially supported by EmbeddingGemma.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import shutil
from pathlib import Path

import torch


def directory_bytes(path: Path) -> int:
    return sum(file.stat().st_size for file in path.rglob("*") if file.is_file())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.source_dir.is_dir():
        raise FileNotFoundError(f"Downloaded snapshot is missing: {args.source_dir}")
    if args.output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(
                f"Output already exists: {args.output_dir}; use --overwrite to replace it"
            )
        resolved = args.output_dir.resolve()
        if resolved == args.source_dir.resolve() or len(resolved.parts) < 3:
            raise ValueError(f"Refusing unsafe output removal: {resolved}")
        shutil.rmtree(resolved)

    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    from sentence_transformers import SentenceTransformer

    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    print(f"loading_source={args.source_dir} dtype={dtype}")
    common_kwargs = {
        "device": "cpu",
        "trust_remote_code": False,
        "local_files_only": True,
        "model_kwargs": {"torch_dtype": dtype, "local_files_only": True},
        "config_kwargs": {"local_files_only": True},
    }
    processor_key = (
        "processor_kwargs"
        if "processor_kwargs" in inspect.signature(SentenceTransformer).parameters
        else "tokenizer_kwargs"
    )
    common_kwargs[processor_key] = {"local_files_only": True}
    model = SentenceTransformer(str(args.source_dir), **common_kwargs)
    model.to(dtype=dtype)
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(args.output_dir), safe_serialization=True)
    del model

    print("verifying_saved_snapshot_offline=1")
    # Verify on CPU in FP32.  This checks that a BF16 snapshot can be restored
    # without relying on CPU BF16 kernel coverage; inference later uses GPU BF16.
    verify_kwargs = dict(common_kwargs)
    verify_kwargs["model_kwargs"] = {
        "torch_dtype": torch.float32,
        "local_files_only": True,
    }
    reloaded = SentenceTransformer(str(args.output_dir), **verify_kwargs)
    reloaded.max_seq_length = 64
    vector = reloaded.encode(
        ["task: classification | query: fix the failing unit test"],
        prompt="",
        normalize_embeddings=True,
        convert_to_tensor=True,
        show_progress_bar=False,
    )
    if tuple(vector.shape) != (1, 768) or not torch.isfinite(vector).all():
        raise RuntimeError(f"Unexpected offline smoke-test result: {tuple(vector.shape)}")

    metadata = {
        "source": "google/embeddinggemma-300m",
        "saved_dtype": args.dtype,
        "embedding_dim": 768,
        "offline_verified": True,
        "directory_bytes": directory_bytes(args.output_dir),
    }
    (args.output_dir / "offline_snapshot.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(
        f"offline_snapshot_saved={args.output_dir} "
        f"size_mb={metadata['directory_bytes']/(1024*1024):.1f}"
    )


if __name__ == "__main__":
    main()
