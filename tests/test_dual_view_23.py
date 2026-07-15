from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import dual_view_23 as d23  # noqa: E402


class DualView23Test(unittest.TestCase):
    def settings(self) -> dict:
        return {
            "fusion_dim": 16,
            "view_dim": 8,
            "dropout": 0.0,
            "protected_indices": [4, 5, 13],
        }

    def test_normalization_masks_volatile_spans(self) -> None:
        first = d23.normalize_current_prompt("Fix /tmp/a.py at line 123")
        second = d23.normalize_current_prompt("Fix /home/me/b.py at line 999")
        self.assertEqual(first, second)
        self.assertIn("<PATH.py>", first)
        self.assertIn("<NUM>", first)

    def test_zero_initialization_preserves_base_logits(self) -> None:
        model = d23.make_adapter(self.settings()).eval()
        base = torch.randn(4, len(d23.ACTIONS))
        output = model(
            torch.randn(4, 16),
            torch.randn(4, 16),
            torch.randn(4, len(d23.ACTIONS)),
            base,
        )
        self.assertTrue(torch.equal(output["logits"], base))

    def test_protected_base_prediction_never_changes(self) -> None:
        model = d23.make_adapter(self.settings()).eval()
        with torch.no_grad():
            model.residual_head.bias.fill_(10.0)
        base = torch.zeros(2, len(d23.ACTIONS))
        base[0, 4] = 5.0
        base[1, 0] = 5.0
        output = model(
            torch.randn(2, 16),
            torch.randn(2, 16),
            torch.randn(2, len(d23.ACTIONS)),
            base,
        )
        self.assertTrue(torch.equal(output["logits"][0], base[0]))
        self.assertFalse(torch.equal(output["logits"][1], base[1]))

    def test_export_restore_round_trip(self) -> None:
        original = d23.make_adapter(self.settings()).eval()
        restored = d23.restore_model(d23.export_model(original), self.settings()).eval()
        self.assertEqual(set(original.state_dict()), set(restored.state_dict()))


if __name__ == "__main__":
    unittest.main()
