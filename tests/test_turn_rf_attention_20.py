from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn


ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))

import turn_rf_attention_20 as r20  # noqa: E402


class TinyTokenizer:
    cls_token_id = 1
    sep_token_id = 2
    pad_token_id = 0
    bos_token_id = None
    eos_token_id = None

    def __call__(self, texts, **kwargs):
        limit = int(kwargs.get("max_length", 1000))
        return {"input_ids": [[3 + ord(char) % 50 for char in text][:limit] for text in texts]}


class TinyEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=16)
        self.embedding = nn.Embedding(64, 16)

    def forward(self, input_ids, attention_mask):
        return SimpleNamespace(last_hidden_state=self.embedding(input_ids))


def sample() -> dict:
    return {
        "id": "session-step_01",
        "session_meta": {
            "user_tier": "pro",
            "language_pref": "ko",
            "turn_index": 2,
            "budget_tokens_remaining": 1000,
            "elapsed_session_sec": 20,
            "workspace": {
                "language_mix": {"py": 1.0},
                "loc": 100,
                "git_dirty": False,
                "open_files": ["src/a.py"],
                "last_ci_status": "none",
            },
        },
        "history": [
            {"role": "user", "content": "old request"},
            {
                "role": "assistant_action",
                "name": "read_file",
                "args": {"path": "a.py"},
                "result_summary": "success",
            },
        ],
        "current_prompt": "please modify a.py",
    }


class TurnRFAttention20Test(unittest.TestCase):
    def test_hash_features_are_deterministic(self) -> None:
        first = r20.hashed_lexical_features("read src/a.py", 16, 8)
        second = r20.hashed_lexical_features("read src/a.py", 16, 8)
        self.assertEqual(first, second)
        self.assertTrue(any("word_hash" in key for key in first))

    def test_recent_event_is_first(self) -> None:
        events = r20.serialize_history_events(sample(), 2)
        self.assertEqual(events[0]["action"], r20.ACTION_TO_ID["read_file"])
        self.assertEqual(events[0]["recency"], 0)

    def test_segment_collate(self) -> None:
        item = {
            "current_text": "now",
            "events": r20.serialize_history_events(sample(), 2),
            "categorical": [1, 1, 1, 1, 1, 1, 0],
            "numeric": np.zeros(3, np.float32),
            "action_sequence": np.asarray([1, 0]),
            "rf_probabilities": np.full(len(r20.ACTIONS), 1 / len(r20.ACTIONS), np.float32),
            "id": "x",
            "label": 0,
        }
        batch = r20.make_segment_collate(TinyTokenizer(), 32, 8, 8, 2)([item])
        self.assertEqual(batch["input_ids"].shape[0], 1)
        self.assertTrue(batch["event_mask"][0, 0])
        self.assertTrue((batch["segment_ids"] == 1).any())
        self.assertEqual(batch["rf_probabilities"].shape, (1, len(r20.ACTIONS)))

    def test_model_forward(self) -> None:
        model = r20.TurnRFAttentionClassifier(
            TinyEncoder(), [3] * 7, [2] * 7, 3, 2, 2, 8, 0.0
        ).eval()
        item = {
            "current_text": "now",
            "events": r20.serialize_history_events(sample(), 2),
            "categorical": [1] * 7,
            "numeric": np.zeros(3, np.float32),
            "action_sequence": np.asarray([1, 0]),
            "rf_probabilities": np.full(len(r20.ACTIONS), 1 / len(r20.ACTIONS), np.float32),
            "id": "x",
            "label": 0,
        }
        batch = r20.make_segment_collate(TinyTokenizer(), 32, 8, 8, 2)([item])
        output = model(**r20.model_inputs(batch))
        self.assertEqual(output["logits"].shape, (1, len(r20.ACTIONS)))
        self.assertEqual(output["group_logits"].shape, (1, len(r20.ACTION_GROUPS)))


if __name__ == "__main__":
    unittest.main()
