from __future__ import annotations

import sys
import unittest
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))

import fusion_reranker_19 as r19  # noqa: E402


class FusionReranker19Test(unittest.TestCase):
    def test_pair_key_and_group(self) -> None:
        read = r19.ACTION_TO_LABEL["read_file"]
        grep = r19.ACTION_TO_LABEL["grep_search"]
        key = r19.pair_key(grep, read)
        self.assertEqual(r19.pair_indices(key), (read, grep))
        self.assertEqual(r19.pair_group(read, grep), "inspect")

    def test_candidate_pairs_respects_protection(self) -> None:
        read = r19.ACTION_TO_LABEL["read_file"]
        grep = r19.ACTION_TO_LABEL["grep_search"]
        edit = r19.ACTION_TO_LABEL["edit_file"]
        patch = r19.ACTION_TO_LABEL["apply_patch"]
        top = np.asarray([[read, grep], [read, grep], [edit, patch]])
        pairs = r19.candidate_pairs(top, ("edit_file",), 2)
        self.assertEqual(pairs, {r19.pair_key(read, grep): 2})

    def test_pair_proposal_can_abstain(self) -> None:
        read = r19.ACTION_TO_LABEL["read_file"]
        grep = r19.ACTION_TO_LABEL["grep_search"]
        base = np.full((2, len(r19.ACTIONS)), 1e-4, dtype=np.float32)
        base[:, read] = [0.51, 0.80]
        base[:, grep] = [0.48, 0.19]
        base /= base.sum(axis=1, keepdims=True)
        proposed, eligible = r19.pair_proposal(
            base,
            np.asarray([0.1, 0.1], dtype=np.float32),
            read,
            grep,
            {"alpha": 2.0, "min_expert_margin": 0.2, "max_base_margin": 0.2},
        )
        self.assertEqual(proposed.tolist(), [grep, grep])
        self.assertEqual(eligible.tolist(), [True, False])

    def test_export_restore_is_exact_enough(self) -> None:
        args = Namespace(hidden_dim=8, probability_hidden_dim=4, dropout=0.0)
        model = r19.make_model(12, args).eval()
        fusion = torch.randn(3, 12)
        probabilities = torch.log_softmax(torch.randn(3, len(r19.ACTIONS)), dim=1)
        expected = model(fusion, probabilities)
        restored = r19.restore_model(
            r19.export_model(model),
            12,
            {"hidden_dim": 8, "probability_hidden_dim": 4, "dropout": 0.0},
        ).eval()
        actual = restored(fusion, probabilities)
        self.assertTrue(torch.allclose(expected, actual, atol=2e-3, rtol=2e-3))

    def test_group_folds_do_not_overlap(self) -> None:
        labels = np.arange(20) % len(r19.ACTIONS)
        groups = np.asarray([f"g{i // 2}" for i in range(20)])
        fold_ids, splits = r19.fold_assignments(labels, groups, 5, 42)
        self.assertTrue(np.all(fold_ids >= 0))
        for train, valid in splits:
            self.assertFalse(set(groups[train]) & set(groups[valid]))


if __name__ == "__main__":
    unittest.main()
