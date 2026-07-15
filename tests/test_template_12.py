from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from template_12_transition_expert import (  # noqa: E402
    ACTIONS,
    fit_template_tables,
    gate_predictions,
    normalize_prompt,
    optimize_gate,
    template_candidates,
)


def sample(prompt: str, last_action: str = "read_file") -> dict:
    return {
        "current_prompt": prompt,
        "history": [
            {
                "role": "assistant_action",
                "name": last_action,
                "result_summary": "completed successfully",
            }
        ],
    }


class TemplateExpertTest(unittest.TestCase):
    def test_normalization_removes_variable_paths_and_numbers(self) -> None:
        first = normalize_prompt("Fix /tmp/project/a.py line 123")
        second = normalize_prompt("Fix /home/user/b.py line 999")
        self.assertEqual(first, second)
        self.assertIn("<PATH.py>", first)
        self.assertIn("<NUM>", first)

    def test_template_backoff(self) -> None:
        train = [sample("Fix /tmp/a.py") for _ in range(4)]
        labels = np.zeros(4, dtype=np.int64)
        tables = fit_template_tables(train, labels, prefix_tokens=14)
        candidates = template_candidates([sample("Fix /var/b.py")], tables, 14)
        self.assertEqual(int(candidates["predictions"][0, 0]), 0)
        self.assertEqual(int(candidates["support"][0, 0]), 4)

    def test_gate_optimizer_never_reduces_validation_macro_f1(self) -> None:
        labels = np.arange(28) % len(ACTIONS)
        base = np.full((28, len(ACTIONS)), 0.01, dtype=np.float32)
        base[np.arange(28), labels] = 0.87
        base /= base.sum(axis=1, keepdims=True)
        candidate = {
            "predictions": np.zeros((28, 1), dtype=np.int16),
            "support": np.full((28, 1), 10, dtype=np.int32),
            "purity": np.full((28, 1), 0.95, dtype=np.float32),
        }
        config, score, _ = optimize_gate(
            labels,
            base,
            candidate,
            supports=(2,),
            purities=(0.8,),
            base_confidences=(1.0,),
            advantages=(-1.0,),
        )
        prediction, _, _ = gate_predictions(base, candidate, config)
        base_prediction = base.argmax(axis=1)
        self.assertGreaterEqual(score, 0.999999)
        self.assertTrue(np.array_equal(prediction, base_prediction))


if __name__ == "__main__":
    unittest.main()
