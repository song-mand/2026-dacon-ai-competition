from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mdeberta_06_multimodal import (  # noqa: E402
    configure_partial_encoder_training,
    focal_cross_entropy,
)


class DummyBackbone(nn.Module):
    def __init__(self, count: int) -> None:
        super().__init__()
        self.layer = nn.ModuleList([nn.Linear(8, 8) for _ in range(count)])


class DummyEncoder(nn.Module):
    def __init__(self, count: int = 12) -> None:
        super().__init__()
        self.embeddings = nn.Embedding(32, 8)
        self.encoder = DummyBackbone(count)


class PartialEncoderTest(unittest.TestCase):
    def test_only_last_two_blocks_are_trainable(self) -> None:
        encoder = DummyEncoder()
        layer_count, trainable = configure_partial_encoder_training(encoder, 2)
        self.assertEqual(layer_count, 12)
        self.assertGreater(trainable, 0)
        self.assertFalse(any(p.requires_grad for p in encoder.embeddings.parameters()))
        for layer in encoder.encoder.layer[:-2]:
            self.assertFalse(any(p.requires_grad for p in layer.parameters()))
        for layer in encoder.encoder.layer[-2:]:
            self.assertTrue(all(p.requires_grad for p in layer.parameters()))

    def test_zero_means_full_encoder_training(self) -> None:
        encoder = DummyEncoder()
        configure_partial_encoder_training(encoder, 2)
        configure_partial_encoder_training(encoder, 0)
        self.assertTrue(all(parameter.requires_grad for parameter in encoder.parameters()))

    def test_focal_zero_matches_cross_entropy(self) -> None:
        logits = torch.randn(5, 4)
        labels = torch.tensor([0, 1, 2, 3, 1])
        expected = nn.functional.cross_entropy(logits, labels, label_smoothing=0.03)
        actual = focal_cross_entropy(logits, labels, None, 0.0, 0.03)
        self.assertTrue(torch.allclose(actual, expected))


if __name__ == "__main__":
    unittest.main()
