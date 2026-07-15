from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))

import reranker_18_conditional as r18  # noqa: E402


class Reranker18Test(unittest.TestCase):
    def probabilities(self) -> tuple[np.ndarray, np.ndarray]:
        base = np.full((4, len(r18.ACTIONS)), 1e-4, dtype=np.float32)
        expert = np.zeros_like(base)
        read = r18.ACTION_TO_LABEL["read_file"]
        grep = r18.ACTION_TO_LABEL["grep_search"]
        base[:, read] = [0.51, 0.55, 0.65, 0.52]
        base[:, grep] = [0.48, 0.44, 0.34, 0.47]
        base /= base.sum(axis=1, keepdims=True)
        expert[:, read] = [0.10, 0.90, 0.95, 0.20]
        expert[:, grep] = [0.90, 0.10, 0.05, 0.80]
        return base, expert

    def test_ordered_top_two(self) -> None:
        base, _ = self.probabilities()
        top = r18.ordered_top_two(base)
        self.assertTrue(np.all(top[:, 0] == r18.ACTION_TO_LABEL["read_file"]))
        self.assertTrue(np.all(top[:, 1] == r18.ACTION_TO_LABEL["grep_search"]))

    def test_pair_gate_can_override_and_abstain(self) -> None:
        base, expert = self.probabilities()
        key = r18.pair_key(
            r18.ACTION_TO_LABEL["read_file"],
            r18.ACTION_TO_LABEL["grep_search"],
        )
        predictions, overridden, counts = r18.apply_pair_gates(
            base,
            expert,
            {
                key: {
                    "alpha": 2.0,
                    "min_expert_margin": 0.20,
                    "max_base_margin": 0.10,
                }
            },
        )
        grep = r18.ACTION_TO_LABEL["grep_search"]
        read = r18.ACTION_TO_LABEL["read_file"]
        self.assertEqual(predictions.tolist(), [grep, read, read, grep])
        self.assertEqual(overridden.tolist(), [True, False, False, True])
        self.assertEqual(counts[key], 2)

    def test_pair_key_round_trip(self) -> None:
        first = r18.ACTION_TO_LABEL["run_tests"]
        second = r18.ACTION_TO_LABEL["lint_or_typecheck"]
        key = r18.pair_key(second, first)
        self.assertEqual(r18.pair_indices(key), (first, second))
        self.assertEqual(r18.group_for_pair(first, second), "execute")

    def test_cross_group_pair_has_no_expert(self) -> None:
        self.assertIsNone(
            r18.group_for_pair(
                r18.ACTION_TO_LABEL["read_file"],
                r18.ACTION_TO_LABEL["run_tests"],
            )
        )


if __name__ == "__main__":
    unittest.main()
