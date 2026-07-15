from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import ovr_hard_negative_25 as o25  # noqa: E402


class OvrHardNegative25Test(unittest.TestCase):
    def settings(self) -> dict:
        return {
            "fusion_dim": 16,
            "event_hidden_dim": 12,
            "hidden_dim": 8,
            "max_events": 3,
            "dropout": 0.0,
        }

    def test_zero_residual_equals_base_margin(self) -> None:
        model = o25.make_model(self.settings(), local_target=0).eval()
        base = torch.randn(4, len(o25.ACTIONS))
        output = model(
            torch.randn(4, 16),
            torch.randn(4, 3, 12),
            torch.tensor([[1, 2, 0]] * 4),
            torch.tensor([[True, True, False]] * 4),
            base,
        )
        expected = o25.group_margins(base)[:, 0]
        self.assertTrue(torch.equal(output["residual"], torch.zeros_like(expected)))
        self.assertTrue(torch.equal(output["binary_logit"], expected))

    def test_zero_calibration_preserves_all_logits(self) -> None:
        base = np.random.default_rng(1).normal(size=(8, len(o25.ACTIONS))).astype(np.float32)
        residuals = np.random.default_rng(2).normal(size=(8, 4)).astype(np.float32)
        result = o25.apply_ovr_residuals(
            base, residuals, np.zeros(4, np.float32), np.zeros(4, np.float32)
        )
        np.testing.assert_array_equal(result, base)

    def test_specialist_preserves_inspect_group_routing(self) -> None:
        base = np.zeros((1, len(o25.ACTIONS)), dtype=np.float32)
        base[0, 0] = 5.0
        base[0, 4] = 4.9
        residuals = np.asarray([[-10.0, 20.0, 0.0, 0.0]], dtype=np.float32)
        result = o25.apply_ovr_residuals(
            base, residuals, np.ones(4, np.float32), np.zeros(4, np.float32)
        )
        self.assertIn(int(result.argmax(axis=1)[0]), o25.TARGET_INDICES)
        self.assertAlmostEqual(float(result[0, list(o25.TARGET_INDICES)].max()), 5.0)

    def test_non_inspect_winner_is_untouched(self) -> None:
        base = np.zeros((1, len(o25.ACTIONS)), dtype=np.float32)
        base[0, 4] = 5.0
        residuals = np.full((1, 4), 100.0, dtype=np.float32)
        result = o25.apply_ovr_residuals(
            base, residuals, np.ones(4, np.float32), np.ones(4, np.float32)
        )
        np.testing.assert_array_equal(result, base)


if __name__ == "__main__":
    unittest.main()
