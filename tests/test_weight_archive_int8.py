from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from weight_archive_int8 import (  # noqa: E402
    SCALE_PREFIX,
    dequantize_tensor,
    quantize_state_dict,
    quantize_tensor,
)


class WeightArchiveInt8Test(unittest.TestCase):
    def test_per_row_roundtrip_has_small_error(self) -> None:
        torch.manual_seed(42)
        source = torch.randn(128, 64, dtype=torch.float16) * 0.05
        quantized, scale = quantize_tensor(source)
        restored = dequantize_tensor(quantized, scale)
        self.assertEqual(quantized.dtype, torch.int8)
        self.assertEqual(tuple(scale.shape), (128,))
        self.assertLess(float((restored - source).abs().mean()), 5e-4)

    def test_small_vectors_remain_float16(self) -> None:
        state = {
            "large.weight": torch.randn(128, 64),
            "norm.weight": torch.randn(64),
        }
        packed, stats = quantize_state_dict(state)
        self.assertEqual(packed["large.weight"].dtype, torch.int8)
        self.assertIn(SCALE_PREFIX + "large.weight", packed)
        self.assertEqual(packed["norm.weight"].dtype, torch.float16)
        self.assertEqual(stats["quantized_tensors"], 1)


if __name__ == "__main__":
    unittest.main()
