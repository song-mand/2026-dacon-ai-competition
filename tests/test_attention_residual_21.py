from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))

import attention_residual_21 as r21  # noqa: E402


class AttentionResidual21Test(unittest.TestCase):
    def settings(self) -> dict:
        return {
            "fusion_dim": 12,
            "event_hidden_dim": 16,
            "attention_dim": 8,
            "dropout": 0.0,
            "max_events": 3,
            "protected_indices": [4, 5, 13],
        }

    def test_marker_state_collection(self) -> None:
        ids = torch.tensor([[1, 10, 2, 20, 3, 10, 0]])
        hidden = torch.arange(1 * 7 * 4, dtype=torch.float32).reshape(1, 7, 4)
        states, roles, mask = r21.gather_marker_states(ids, hidden, 10, 20, 3)
        self.assertEqual(roles.tolist(), [[1, 2, 1]])
        self.assertEqual(mask.tolist(), [[True, True, True]])
        self.assertTrue(torch.equal(states[0, 1], hidden[0, 3]))

    def test_zero_initialization_preserves_base_logits(self) -> None:
        model = r21.make_adapter(self.settings()).eval()
        base = torch.randn(5, len(r21.ACTIONS))
        output = model(
            torch.randn(5, 12),
            torch.randn(5, 3, 16),
            torch.tensor([[1, 2, 0]] * 5),
            torch.tensor([[True, True, False]] * 5),
            base,
        )
        self.assertTrue(torch.equal(output["logits"], base))

    def test_protected_prediction_never_changes(self) -> None:
        model = r21.make_adapter(self.settings()).eval()
        with torch.no_grad():
            model.residual_head.bias.fill_(10.0)
        base = torch.zeros(2, len(r21.ACTIONS))
        base[0, 4] = 5.0
        base[1, 0] = 5.0
        output = model(
            torch.randn(2, 12),
            torch.randn(2, 3, 16),
            torch.tensor([[1, 0, 0], [1, 0, 0]]),
            torch.tensor([[True, False, False], [True, False, False]]),
            base,
        )
        self.assertTrue(torch.equal(output["logits"][0], base[0]))
        self.assertFalse(torch.equal(output["logits"][1], base[1]))

    def test_active_bias_preserves_protected_rows(self) -> None:
        base = np.zeros((2, len(r21.ACTIONS)), np.float32)
        base[0, 4] = 2.0
        base[1, 0] = 2.0
        logits = base.copy()
        bias = np.ones(len(r21.ACTIONS), np.float32)
        result = r21.apply_active_bias(logits, base, bias, (4, 5, 13))
        np.testing.assert_array_equal(result[0], base[0])
        np.testing.assert_array_equal(result[1], base[1] + 1.0)

    def test_session_folds_do_not_overlap(self) -> None:
        labels = np.arange(30) % len(r21.ACTIONS)
        groups = np.asarray([f"g{index // 3}" for index in range(30)])
        _, splits = r21.fold_splits(labels, groups, 5, 42)
        for train, valid in splits:
            self.assertFalse(set(groups[train]) & set(groups[valid]))


if __name__ == "__main__":
    unittest.main()
