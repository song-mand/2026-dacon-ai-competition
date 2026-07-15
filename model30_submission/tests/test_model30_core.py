"""Small non-dataset smoke test for FAST-30 modules."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from model30_field_aware import (  # noqa: E402
    LEXICAL_DIM,
    RESULT_STATUS_SIZE,
    ARG_TYPE_SIZE,
    FieldAwareHead,
    lexical_features,
    structured_action_events,
)


def main() -> None:
    torch.manual_seed(7)
    torch.set_num_threads(1)
    batch = 2
    head = FieldAwareHead(
        fusion_dim=940,
        description_embeddings=torch.randn(14, 768),
        max_actions=6,
        semantic_dim=64,
        heads=4,
        layers=1,
    )
    output = head(
        torch.randn(batch, 5, 1536),
        torch.ones(batch, 5, dtype=torch.bool),
        torch.randn(batch, 940),
        torch.randn(batch, 14),
        torch.randint(0, 15, (batch, 6)),
        torch.randint(0, RESULT_STATUS_SIZE, (batch, 6)),
        torch.randint(0, ARG_TYPE_SIZE, (batch, 6)),
        torch.randn(batch, LEXICAL_DIM),
    )
    assert output["logits"].shape == (batch, 14)
    assert output["attention"].shape == (batch, 14, 8)
    loss = torch.nn.functional.cross_entropy(output["logits"], torch.tensor([0, 7]))
    loss.backward()

    sample = {
        "current_prompt": "spec 파일을 열어서 현재 테스트 내용을 보여줘",
        "history": [
            {"role": "user", "content": "components 문서를 찾아보자"},
            {
                "role": "assistant_action",
                "name": "grep_search",
                "args": {"pattern": "Button"},
                "result_summary": "found 4 matches",
            },
        ],
        "session_meta": {
            "turn_index": 2,
            "budget_tokens_remaining": 12000,
            "workspace": {
                "open_files": ["components/Button.tsx"],
                "git_dirty": True,
                "last_ci_status": "failed",
            },
        },
    }
    assert lexical_features(sample).shape == (LEXICAL_DIM,)
    action_ids, result_ids, arg_ids = structured_action_events(sample, 6)
    assert action_ids.shape == result_ids.shape == arg_ids.shape == (6,)
    print("model30_core_test=PASS")


if __name__ == "__main__":
    main()
