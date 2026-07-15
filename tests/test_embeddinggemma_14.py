from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from embeddinggemma_14_semantic import (  # noqa: E402
    ACTIONS,
    CLASSIFICATION_PREFIX,
    SemanticActionHead,
    build_feature_config,
    classification_text,
    encoder_dtype,
    macro_f1,
    optimize_bias,
    structured_matrix,
)


def sample(prompt: str, last_action: str = "read_file") -> dict:
    return {
        "id": "sess_sim_1-step_02",
        "current_prompt": prompt,
        "session_meta": {
            "user_tier": "pro",
            "language_pref": "mixed",
            "turn_index": 2,
            "budget_tokens_remaining": 4096,
            "elapsed_session_sec": 12,
            "workspace": {
                "language_mix": {"py": 0.8, "sql": 0.2},
                "loc": 1200,
                "git_dirty": True,
                "open_files": ["src/a.py"],
                "last_ci_status": "failed",
            },
        },
        "history": [
            {"role": "user", "content": "inspect it"},
            {
                "role": "assistant_action",
                "name": last_action,
                "args": {"path": "src/a.py"},
                "result_summary": "completed successfully",
            },
        ],
    }


class EmbeddingGemma14Test(unittest.TestCase):
    def test_official_classification_instruction_is_used_once(self) -> None:
        value = classification_text(sample("테스트를 fix해줘"))
        self.assertTrue(value.startswith(CLASSIFICATION_PREFIX))
        self.assertEqual(value.count(CLASSIFICATION_PREFIX), 1)

    def test_structured_features_are_stable_and_finite(self) -> None:
        samples = [sample("fix it"), sample("파일을 읽어줘", "run_bash")]
        config = build_feature_config(samples)
        matrix = structured_matrix(samples, config)
        self.assertEqual(tuple(matrix.shape), (2, config["structured_dim"]))
        self.assertTrue(np.isfinite(matrix).all())

    def test_head_forward_and_backward(self) -> None:
        model = SemanticActionHead(embedding_dim=768, structured_dim=80, dropout=0.1)
        output = model(torch.randn(3, 768), torch.randn(3, 80))
        self.assertEqual(tuple(output["logits"].shape), (3, len(ACTIONS)))
        self.assertEqual(tuple(output["group_logits"].shape), (3, 4))
        output["logits"].sum().backward()
        self.assertTrue(any(parameter.grad is not None for parameter in model.parameters()))

    def test_bias_optimizer_never_reduces_macro_f1(self) -> None:
        rng = np.random.default_rng(42)
        logits = rng.normal(size=(140, len(ACTIONS))).astype(np.float32)
        labels = np.arange(140) % len(ACTIONS)
        raw = macro_f1(logits, labels, np.zeros(len(ACTIONS), dtype=np.float32))
        _, calibrated = optimize_bias(logits, labels, rounds=1, max_abs=0.2, step=0.1)
        self.assertGreaterEqual(calibrated + 1e-10, raw)

    def test_fp16_is_rejected_explicitly(self) -> None:
        with self.assertRaises(ValueError):
            encoder_dtype(torch.device("cpu"), "fp16")


if __name__ == "__main__":
    unittest.main()
