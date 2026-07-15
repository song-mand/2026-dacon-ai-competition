from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qwen3_15_lora_prototype import (  # noqa: E402
    ACTIONS,
    PrototypeActionHead,
    align_base_state_dict,
    compute_loss,
    find_lora_target_modules,
    last_token_pool,
    serialize_context,
)


class TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(4, 4)


class TinyAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            setattr(self, name, nn.Linear(4, 4))


class TinyMlp(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        for name in ("gate_proj", "up_proj", "down_proj"):
            setattr(self, name, nn.Linear(4, 4))


class TinyBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = TinyAttention()
        self.mlp = TinyMlp()


class TinyQwen(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList([TinyBlock() for _ in range(3)])


class Qwen315Test(unittest.TestCase):
    def test_current_prompt_is_after_history(self) -> None:
        sample = {
            "current_prompt": "CURRENT REQUEST",
            "history": [
                {"role": "user", "content": "older"},
                {
                    "role": "assistant_action",
                    "name": "read_file",
                    "args": {},
                    "result_summary": "done",
                },
            ],
            "session_meta": {"workspace": {}},
        }
        text = serialize_context(sample, recent_events=8)
        self.assertLess(text.index("ACTION: read_file"), text.index("CURRENT REQUEST"))

    def test_last_token_pool_handles_left_and_right_padding(self) -> None:
        hidden = torch.arange(2 * 4 * 3).reshape(2, 4, 3).float()
        left_mask = torch.tensor([[0, 1, 1, 1], [0, 0, 1, 1]])
        self.assertTrue(torch.equal(last_token_pool(hidden, left_mask), hidden[:, -1]))
        right_mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]])
        pooled = last_token_pool(hidden, right_mask)
        self.assertTrue(torch.equal(pooled[0], hidden[0, 2]))
        self.assertTrue(torch.equal(pooled[1], hidden[1, 1]))

    def test_prototype_head_forward_and_loss(self) -> None:
        head = PrototypeActionHead(
            hidden_size=32,
            structured_dim=20,
            prototype_init=torch.randn(len(ACTIONS), 32),
            structured_hidden=8,
            dropout=0.0,
        )
        output = head(torch.randn(4, 32), torch.randn(4, 20))
        self.assertEqual(tuple(output["logits"].shape), (4, len(ACTIONS)))
        args = SimpleNamespace(
            focal_gamma=1.0,
            label_smoothing=0.02,
            prototype_loss_weight=0.25,
            group_loss_weight=0.1,
        )
        loss, parts = compute_loss(
            output, torch.tensor([0, 1, 4, 13]), torch.ones(len(ACTIONS)), args
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(set(parts), {"action", "prototype", "group"})
        loss.backward()

    def test_causal_lm_prefix_is_removed_for_base_model(self) -> None:
        model = TinyModel()
        source = {"model." + key: value.clone() for key, value in model.state_dict().items()}
        aligned, missing = align_base_state_dict(model, source)
        self.assertFalse(missing)
        self.assertEqual(set(aligned), set(model.state_dict()))

    def test_exact_lora_targets_work_when_layers_is_root_module(self) -> None:
        targets = find_lora_target_modules(TinyQwen(), [1, 2])
        self.assertEqual(len(targets), 14)
        self.assertTrue(all(name.startswith(("layers.1.", "layers.2.")) for name in targets))


if __name__ == "__main__":
    unittest.main()
