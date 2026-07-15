from __future__ import annotations

import unittest

import numpy as np
import torch

from mdeberta_06_multimodal import ACTIONS
from mdeberta_29_label_graph import (
    build_action_graph,
    build_hard_negative_mask,
    hard_negative_margin_loss,
    tune_class_bias,
)


class LabelGraphUtilitiesTest(unittest.TestCase):
    def test_action_graph_shapes_and_finiteness(self) -> None:
        samples = [
            {
                "id": "s1-step_01",
                "history": [{"role": "assistant_action", "name": "read_file"}],
            },
            {
                "id": "s2-step_01",
                "history": [{"role": "assistant_action", "name": "run_bash"}],
            },
        ]
        graph, transition, hard = build_action_graph(samples, np.asarray([1, 8]))
        self.assertEqual(tuple(graph.shape), (len(ACTIONS), len(ACTIONS)))
        self.assertEqual(tuple(transition.shape), (len(ACTIONS) + 1, len(ACTIONS)))
        self.assertEqual(tuple(hard.shape), (len(ACTIONS), len(ACTIONS)))
        self.assertTrue(torch.isfinite(graph).all())
        self.assertTrue(torch.isfinite(transition).all())
        self.assertFalse(bool(torch.diag(hard).any()))

    def test_hard_negative_margin_rewards_separation(self) -> None:
        labels = torch.tensor([0, 1])
        mask = build_hard_negative_mask()
        bad = torch.zeros(2, len(ACTIONS))
        good = bad.clone()
        good[0, 0] = 2.0
        good[1, 1] = 2.0
        self.assertLess(
            float(hard_negative_margin_loss(good, labels, mask, 0.3)),
            float(hard_negative_margin_loss(bad, labels, mask, 0.3)),
        )

    def test_bias_tuning_never_reduces_training_objective(self) -> None:
        labels = np.asarray([0, 0, 1, 1, 2, 2])
        logits = np.zeros((len(labels), len(ACTIONS)), dtype=np.float32)
        bias, score = tune_class_bias(labels, logits)
        self.assertEqual(tuple(bias.shape), (len(ACTIONS),))
        self.assertGreaterEqual(score, 0.0)


if __name__ == "__main__":
    unittest.main()

