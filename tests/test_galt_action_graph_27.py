from __future__ import annotations

import numpy as np
import torch

from galt_action_graph_27 import (
    GaLTResidual,
    STATUS_FAILURE,
    STATUS_SUCCESS,
    build_transition_adjacency,
    history_arrays,
    result_status,
)
from mdeberta_06_multimodal import ACTIONS


def event(name: str, result: str) -> dict[str, str]:
    return {
        "role": "assistant_action",
        "name": name,
        "result_summary": result,
    }


def test_history_arrays_keep_recent_actions_and_statuses() -> None:
    samples = [
        {
            "history": [
                event("read_file", "completed"),
                event("grep_search", "failed: missing"),
                event("run_tests", "passed"),
            ]
        }
    ]
    actions, statuses, mask = history_arrays(samples, max_actions=2)
    assert actions.tolist() == [[2, 9]]
    assert statuses.tolist() == [[STATUS_FAILURE, STATUS_SUCCESS]]
    assert mask.tolist() == [[True, True]]
    assert result_status(event("run_bash", "Traceback error")) == STATUS_FAILURE


def test_fold_graph_does_not_use_validation_target() -> None:
    actions = torch.tensor([[1, 2, 0], [2, 3, 0], [4, 0, 0]], dtype=torch.int16)
    mask = actions.ne(0)
    labels_a = np.asarray([2, 3, 4])
    labels_b = np.asarray([2, 3, 13])
    train_rows = np.asarray([0, 1])
    graph_a = build_transition_adjacency(actions, mask, labels_a, train_rows, 0.25)
    graph_b = build_transition_adjacency(actions, mask, labels_b, train_rows, 0.25)
    torch.testing.assert_close(graph_a, graph_b)
    torch.testing.assert_close(graph_a.sum(dim=1), torch.ones(len(ACTIONS)))


def test_zero_initialized_residual_preserves_base_logits() -> None:
    model = GaLTResidual(
        embedding_dim=16,
        meta_dim=11,
        hidden_dim=16,
        max_actions=4,
        dropout=0.0,
        adjacency=torch.eye(len(ACTIONS)),
        protected_indices=(4, 5, 13),
    ).eval()
    base = torch.randn(3, len(ACTIONS))
    output = model(
        current=torch.randn(3, 16),
        action_sequence=torch.tensor([[1, 2, 0, 0], [0, 0, 0, 0], [8, 9, 10, 0]]),
        statuses=torch.tensor([[1, 2, 0, 0], [0, 0, 0, 0], [1, 1, 2, 0]]),
        action_mask=torch.tensor([[1, 1, 0, 0], [0, 0, 0, 0], [1, 1, 1, 0]], dtype=torch.bool),
        meta=torch.randn(3, 11),
        base_logits=base,
        compute_mla=True,
    )
    torch.testing.assert_close(output["logits"], base)
    assert output["mla_logits"].shape == (3, len(ACTIONS))
    assert output["mla_mask"].tolist() == [True, False, True]
