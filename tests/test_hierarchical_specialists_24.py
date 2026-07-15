from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import hierarchical_specialists_24 as h24  # noqa: E402


class HierarchicalSpecialists24Test(unittest.TestCase):
    def settings(self) -> dict:
        return {
            "fusion_dim": 16,
            "event_hidden_dim": 12,
            "hidden_dim": 8,
            "max_events": 3,
            "dropout": 0.0,
        }

    def inputs(self, rows: int = 4) -> tuple[torch.Tensor, ...]:
        return (
            torch.randn(rows, 16),
            torch.randn(rows, 3, 12),
            torch.tensor([[1, 2, 0]] * rows),
            torch.tensor([[True, True, False]] * rows),
        )

    def test_zero_initialization_preserves_predictions(self) -> None:
        model = h24.make_model(self.settings()).eval()
        base = torch.randn(4, len(h24.ACTIONS))
        output = model(*self.inputs(), base)["logits"]
        self.assertTrue(torch.equal(output.argmax(dim=-1), base.argmax(dim=-1)))
        self.assertTrue(torch.allclose(output, base, atol=1e-6))

    def test_untouched_base_prediction_is_exactly_unchanged(self) -> None:
        model = h24.make_model(self.settings()).eval()
        with torch.no_grad():
            for specialist in model.specialists.values():
                specialist.delta_head.bias.fill_(20.0)
        base = torch.zeros(1, len(h24.ACTIONS))
        base[0, 4] = 5.0
        output = model(*self.inputs(1), base)["logits"]
        self.assertTrue(torch.equal(output, base))

    def test_specialist_cannot_change_winning_group(self) -> None:
        model = h24.make_model(self.settings()).eval()
        with torch.no_grad():
            model.specialists["inspect"].delta_head.bias[1] = 30.0
        base = torch.zeros(1, len(h24.ACTIONS))
        base[0, 0] = 5.0
        base[0, 4] = 4.9
        output = model(*self.inputs(1), base)["logits"]
        prediction = int(output.argmax(dim=-1))
        self.assertIn(prediction, h24.SPECIALIST_GROUPS["inspect"])
        self.assertAlmostEqual(
            float(output[0, list(h24.SPECIALIST_GROUPS["inspect"])].max()),
            5.0,
            places=5,
        )

    def test_group_bias_keeps_untouched_rows_unchanged(self) -> None:
        base = np.zeros((2, len(h24.ACTIONS)), dtype=np.float32)
        base[0, 4] = 3.0
        base[1, 0] = 3.0
        biases = {
            name: np.ones(len(indices), dtype=np.float32)
            for name, indices in h24.SPECIALIST_GROUPS.items()
        }
        result = h24.apply_group_biases(base, base, biases)
        np.testing.assert_array_equal(result[0], base[0])


if __name__ == "__main__":
    unittest.main()
