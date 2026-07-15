from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mdeberta_09_hierarchical_transition import (  # noqa: E402
    ACTIONS,
    HierarchicalTransitionClassifier,
    class_weights,
    compute_loss,
    serialize_history,
)


class DummyEncoder(nn.Module):
    def __init__(self, hidden_size: int = 32) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden_size)
        self.embedding = nn.Embedding(64, hidden_size)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, **_: object):
        return SimpleNamespace(last_hidden_state=self.embedding(input_ids))


class HierarchicalTransitionTest(unittest.TestCase):
    def test_history_is_chronological_with_recency(self) -> None:
        sample = {
            "history": [
                {"role": "user", "content": "first"},
                {
                    "role": "assistant_action",
                    "name": "read_file",
                    "args": {},
                    "result_summary": "done",
                },
            ]
        }
        text = serialize_history(sample, recent_events=12)
        self.assertLess(text.index("HISTORY_RECENCY=1"), text.index("HISTORY_RECENCY=0"))
        self.assertLess(text.index("[HIST_USER]"), text.index("[HIST_ACTION]"))

    def test_dual_stream_forward_and_backward(self) -> None:
        model = HierarchicalTransitionClassifier(
            DummyEncoder(),
            categorical_sizes=[4, 4, 4, 3, 3, 15, 15],
            categorical_dims=[4, 4, 4, 2, 4, 4, 4],
            num_numeric=10,
            max_actions=3,
            max_events=4,
            dropout=0.1,
            event_dim=32,
            fusion_dim=64,
        )
        batch_size = 2
        output = model(
            prompt_input_ids=torch.randint(0, 64, (batch_size, 8)),
            prompt_attention_mask=torch.ones(batch_size, 8, dtype=torch.long),
            history_input_ids=torch.randint(0, 64, (batch_size, 12)),
            history_attention_mask=torch.ones(batch_size, 12, dtype=torch.long),
            history_event_positions=torch.tensor([[1, 5, 0, 0], [0, 0, 0, 0]]),
            history_event_roles=torch.tensor([[1, 2, 0, 0], [0, 0, 0, 0]]),
            history_event_mask=torch.tensor([[True, True, False, False], [False, False, False, False]]),
            categorical=torch.tensor([[1, 1, 1, 1, 1, 1, 1], [2, 2, 2, 2, 2, 2, 2]]),
            numeric=torch.randn(batch_size, 10),
            action_sequence=torch.tensor([[1, 2, 0], [0, 0, 0]]),
        )
        self.assertEqual(tuple(output["logits"].shape), (batch_size, len(ACTIONS)))
        self.assertEqual(tuple(output["group_logits"].shape), (batch_size, 4))
        self.assertEqual(tuple(output["gates"].shape), (batch_size, 2))
        args = SimpleNamespace(
            focal_gamma=1.5,
            label_smoothing=0.03,
            global_aux_weight=0.2,
            group_loss_weight=0.25,
            within_group_weight=0.5,
            transition_weight=0.2,
        )
        loss, components = compute_loss(
            output, torch.tensor([0, 13]), torch.ones(len(ACTIONS)), args
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(set(components), {"action", "global", "group", "within", "transition"})
        loss.backward()

    def test_macro_f1_weight_modes_are_finite(self) -> None:
        labels = np.asarray([0] * 20 + [1] * 5 + [2], dtype=np.int64)
        for mode in ("balanced", "sqrt_balanced", "effective_number"):
            weights = class_weights(labels, mode, beta=0.9999)
            self.assertEqual(tuple(weights.shape), (len(ACTIONS),))
            self.assertTrue(torch.isfinite(weights).all())


if __name__ == "__main__":
    unittest.main()
