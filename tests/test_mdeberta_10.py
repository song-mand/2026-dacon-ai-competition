from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mdeberta_10_macro_f1 import (  # noqa: E402
    ACTIONS,
    MacroF1ActionClassifier,
    class_weights,
    compute_loss,
    positive_weights,
)


class DummyEncoder(nn.Module):
    def __init__(self, hidden_size: int = 32) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden_size)
        self.embedding = nn.Embedding(64, hidden_size)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, **_: object):
        return SimpleNamespace(last_hidden_state=self.embedding(input_ids))


class MacroF1ModelTest(unittest.TestCase):
    def test_forward_and_macro_losses(self) -> None:
        model = MacroF1ActionClassifier(
            DummyEncoder(),
            categorical_sizes=[4, 4, 4, 3, 3, 15, 15],
            categorical_dims=[4, 4, 4, 2, 4, 4, 4],
            num_numeric=10,
            max_actions=3,
            dropout=0.1,
        )
        batch_size = 3
        output = model(
            input_ids=torch.randint(0, 64, (batch_size, 12)),
            attention_mask=torch.ones(batch_size, 12, dtype=torch.long),
            categorical=torch.tensor(
                [[1, 1, 1, 1, 1, 1, 1], [2, 2, 2, 2, 2, 2, 2], [1, 2, 1, 2, 1, 2, 1]]
            ),
            numeric=torch.randn(batch_size, 10),
            action_sequence=torch.tensor([[1, 2, 0], [0, 0, 0], [3, 4, 5]]),
        )
        for name in ("logits", "global_logits", "ovr_logits", "prototype_logits"):
            self.assertEqual(tuple(output[name].shape), (batch_size, len(ACTIONS)))
        self.assertTrue((output["ovr_gates"] > 0).all())
        labels = torch.tensor([0, 5, 13])
        args = SimpleNamespace(
            focal_gamma=1.5,
            label_smoothing=0.03,
            asl_gamma_positive=1.0,
            asl_gamma_negative=4.0,
            asl_clip=0.05,
            global_aux_weight=0.2,
            ovr_loss_weight=0.5,
            prototype_loss_weight=0.1,
            group_loss_weight=0.15,
        )
        loss, parts = compute_loss(
            output,
            labels,
            torch.ones(len(ACTIONS)),
            torch.ones(len(ACTIONS)),
            args,
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(set(parts), {"action", "global", "ovr", "prototype", "group"})
        loss.backward()

    def test_rare_classes_receive_larger_positive_weights(self) -> None:
        labels = np.asarray([0] * 100 + [1] * 20 + [2] * 5, dtype=np.int64)
        weights = positive_weights(labels, cap=5.0)
        self.assertGreater(float(weights[2]), float(weights[1]))
        self.assertGreater(float(weights[1]), float(weights[0]))
        self.assertLessEqual(float(weights.max()), 5.0)

    def test_class_weight_modes(self) -> None:
        labels = np.asarray([0] * 20 + [1] * 5 + [2], dtype=np.int64)
        for mode in ("balanced", "sqrt_balanced", "effective_number"):
            values = class_weights(labels, mode, beta=0.9999)
            self.assertEqual(tuple(values.shape), (len(ACTIONS),))
            self.assertTrue(torch.isfinite(values).all())


if __name__ == "__main__":
    unittest.main()
