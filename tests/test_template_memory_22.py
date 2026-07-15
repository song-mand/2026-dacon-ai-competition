from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))

import audit_template_memory_22 as audit  # noqa: E402


class TemplateMemory22Test(unittest.TestCase):
    def test_strict_normalization_masks_paths_and_numbers(self) -> None:
        first = audit.normalize_prompt("Fix /tmp/a.py at line 123", abstract=False)
        second = audit.normalize_prompt("Fix /home/me/b.py at line 999", abstract=False)
        self.assertEqual(first, second)
        self.assertIn("<PATH.py>", first)
        self.assertIn("<NUM>", first)

    def test_abstract_normalization_masks_quoted_payload(self) -> None:
        first = audit.normalize_prompt("rename 'old_name' now", abstract=True)
        second = audit.normalize_prompt('rename "new_name" now', abstract=True)
        self.assertEqual(first, second)
        self.assertIn("<ARG>", first)

    def test_excluded_target_is_never_selected(self) -> None:
        predictions = np.asarray([[13, 7], [7, -1]], dtype=np.int16)
        supports = np.asarray([[10, 3], [4, 0]], dtype=np.int32)
        purities = np.asarray([[1.0, 1.0], [1.0, 0.0]], dtype=np.float32)
        lower = np.asarray([[0.8, 0.5], [0.6, 0.0]], dtype=np.float32)
        selected, _ = audit.choose_candidates(
            predictions,
            supports,
            purities,
            lower,
            min_support=2,
            min_purity=0.7,
            min_lower=0.0,
            excluded_indices=(13,),
        )
        self.assertEqual(selected.tolist(), [7, 7])


if __name__ == "__main__":
    unittest.main()
