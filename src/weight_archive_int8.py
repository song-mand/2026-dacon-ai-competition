"""Compact safetensors weights with symmetric per-row INT8 quantization.

This format is intended for submission transport. At inference the tensors
are dequantized to float16 before ``load_state_dict``. Two-dimensional and
higher tensors dominate Transformer checkpoint size and receive one scale per
first-dimension row; small tensors remain float16.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


SCALE_PREFIX = "__int8_scale__."
MIN_QUANTIZED_ELEMENTS = 4096


def quantize_tensor(tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    value = tensor.detach().to(device="cpu", dtype=torch.float32)
    reduce_dims = tuple(range(1, value.ndim))
    scale = value.abs().amax(dim=reduce_dims).clamp_min(1e-8) / 127.0
    broadcast_shape = (value.shape[0],) + (1,) * (value.ndim - 1)
    quantized = torch.round(value / scale.reshape(broadcast_shape)).clamp(-127, 127)
    return quantized.to(torch.int8).contiguous(), scale.to(torch.float16).contiguous()


def dequantize_tensor(
    quantized: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype = torch.float16
) -> torch.Tensor:
    broadcast_shape = (quantized.shape[0],) + (1,) * (quantized.ndim - 1)
    return (
        quantized.to(torch.float32)
        * scale.to(torch.float32).reshape(broadcast_shape)
    ).to(dtype).contiguous()


def quantize_state_dict(
    state: dict[str, torch.Tensor], min_elements: int = MIN_QUANTIZED_ELEMENTS
) -> tuple[dict[str, torch.Tensor], dict[str, float | int]]:
    packed: dict[str, torch.Tensor] = {}
    source_bytes = 0
    packed_bytes = 0
    quantized_tensors = 0
    estimated_squared_error = 0.0
    total_values = 0
    max_error_bound = 0.0

    for name, tensor in state.items():
        value = tensor.detach().cpu().contiguous()
        source_bytes += value.numel() * value.element_size()
        if value.is_floating_point() and value.ndim >= 2 and value.numel() >= min_elements:
            quantized, scale = quantize_tensor(value)
            packed[name] = quantized
            packed[SCALE_PREFIX + name] = scale
            # For rounding to the nearest INT8 value, error is bounded by
            # scale/2. Estimate RMSE as uniform quantization noise without
            # materializing another full-size float32 tensor.
            values_per_row = value.numel() // value.shape[0]
            estimated_squared_error += float(
                scale.float().square().sum() * (values_per_row / 12.0)
            )
            total_values += value.numel()
            max_error_bound = max(max_error_bound, float(scale.max()) / 2.0)
            quantized_tensors += 1
        elif value.is_floating_point():
            packed[name] = value.to(torch.float16)
        else:
            packed[name] = value

    for tensor in packed.values():
        packed_bytes += tensor.numel() * tensor.element_size()
    rmse = (estimated_squared_error / max(1, total_values)) ** 0.5
    stats: dict[str, float | int] = {
        "source_bytes": source_bytes,
        "packed_bytes": packed_bytes,
        "quantized_tensors": quantized_tensors,
        "quantized_values": total_values,
        "rmse": rmse,
        "max_abs_error_bound": max_error_bound,
    }
    return packed, stats


def load_int8_state(
    path: Path, dtype: torch.dtype = torch.float16
) -> dict[str, torch.Tensor]:
    packed = load_file(path, device="cpu")
    state: dict[str, torch.Tensor] = {}
    for name, tensor in packed.items():
        if name.startswith(SCALE_PREFIX):
            continue
        scale = packed.get(SCALE_PREFIX + name)
        if scale is not None:
            state[name] = dequantize_tensor(tensor, scale, dtype)
        elif tensor.is_floating_point():
            state[name] = tensor.to(dtype).contiguous()
        else:
            state[name] = tensor.contiguous()
    return state


def quantize_file(source: Path, destination: Path) -> dict[str, float | int]:
    state = load_file(source, device="cpu")
    packed, stats = quantize_state_dict(state)
    destination.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        packed,
        destination,
        metadata={
            "format": "symmetric_per_row_int8_v1",
            "source_name": source.name,
        },
    )
    stats["file_bytes"] = destination.stat().st_size
    return stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stats = quantize_file(args.source, args.destination)
    ratio = float(stats["packed_bytes"]) / max(1, int(stats["source_bytes"]))
    print(
        f"int8_checkpoint_saved={args.destination} "
        f"source_mb={int(stats['source_bytes'])/(1024*1024):.1f} "
        f"packed_mb={int(stats['packed_bytes'])/(1024*1024):.1f} "
        f"ratio={ratio:.3f} tensors={stats['quantized_tensors']} "
        f"rmse={float(stats['rmse']):.8f} "
        f"max_abs_error_bound={float(stats['max_abs_error_bound']):.8f}"
    )


if __name__ == "__main__":
    main()
