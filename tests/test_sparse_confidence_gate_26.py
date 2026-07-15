from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import sparse_confidence_gate_26 as model  # noqa: E402


class SparseConfidenceGate26Test(unittest.TestCase):
    def test_normalization_masks_paths_and_numbers(self) -> None:
        first = model.normalize_lexical("Read /tmp/a.py line 12")
        second = model.normalize_lexical("Read /home/me/b.py line 99")
        self.assertEqual(first, second)
        self.assertIn("<PATH.py>", first)
        self.assertIn("<NUM>", first)

    def test_disabled_thresholds_preserve_base(self) -> None:
        base = np.asarray([0, 1, 2, 3], dtype=np.int64)
        sparse = np.asarray([1, 0, 3, 2], dtype=np.int64)
        probability = np.ones(4, dtype=np.float32)
        thresholds = np.full(len(model.ACTIONS), 1.1, dtype=np.float32)
        final, changed = model.apply_thresholds(
            base, sparse, probability, thresholds, np.ones(4, dtype=bool)
        )
        np.testing.assert_array_equal(final, base)
        self.assertFalse(changed.any())

    def test_protected_base_and_candidate_are_ineligible(self) -> None:
        edit = model.ACTION_TO_LABEL["edit_file"]
        write = model.ACTION_TO_LABEL["write_file"]
        read = model.ACTION_TO_LABEL["read_file"]
        grep = model.ACTION_TO_LABEL["grep_search"]
        eligible = model.eligible_disagreements(
            np.asarray([edit, read, read]),
            np.asarray([grep, write, grep]),
            (edit, write),
        )
        self.assertEqual(eligible.tolist(), [False, False, True])

    def test_prediction_logits_match_requested_prediction(self) -> None:
        logits = np.asarray([[2.0, 1.0, 0.0], [0.0, 2.0, 1.0]], dtype=np.float32)
        predictions = np.asarray([1, 1], dtype=np.int64)
        final = model.prediction_logits(logits, predictions)
        np.testing.assert_array_equal(final.argmax(axis=1), predictions)


if __name__ == "__main__":
    unittest.main()
