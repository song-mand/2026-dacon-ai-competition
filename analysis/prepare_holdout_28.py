"""Create a fixed, session-disjoint validation manifest from sess_sim rows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupShuffleSplit


def session_id(sample_id: str) -> str:
    return sample_id.rsplit("-step_", maxsplit=1)[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dev-output", type=Path, default=None)
    parser.add_argument("--eval-output", type=Path, default=None)
    parser.add_argument("--valid-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=2028)
    args = parser.parse_args()

    ids: list[str] = []
    with args.train_jsonl.open(encoding="utf-8") as file:
        for line in file:
            sample_id = str(json.loads(line)["id"])
            if sample_id.startswith("sess_sim_"):
                ids.append(sample_id)
    groups = np.asarray([session_id(sample_id) for sample_id in ids])
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=args.valid_size, random_state=args.seed
    )
    _, valid_rows = next(splitter.split(ids, groups=groups))
    selected = sorted(ids[index] for index in valid_rows)
    selected_groups = {session_id(sample_id) for sample_id in selected}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(selected) + "\n", encoding="utf-8")
    print(
        f"holdout_manifest={args.output} rows={len(selected):,} "
        f"sessions={len(selected_groups):,} sim_rows={len(ids):,} "
        f"fraction={len(selected)/len(ids):.4f} seed={args.seed}"
    )
    if (args.dev_output is None) != (args.eval_output is None):
        raise ValueError("--dev-output and --eval-output must be provided together")
    if args.dev_output is not None and args.eval_output is not None:
        selected_groups_array = np.asarray(sorted(selected_groups))
        half_splitter = GroupShuffleSplit(
            n_splits=1, test_size=0.5, random_state=args.seed + 1
        )
        dev_group_rows, eval_group_rows = next(
            half_splitter.split(
                selected_groups_array,
                groups=selected_groups_array,
            )
        )
        dev_groups = set(selected_groups_array[dev_group_rows])
        eval_groups = set(selected_groups_array[eval_group_rows])
        dev_ids = [sample_id for sample_id in selected if session_id(sample_id) in dev_groups]
        eval_ids = [sample_id for sample_id in selected if session_id(sample_id) in eval_groups]
        args.dev_output.parent.mkdir(parents=True, exist_ok=True)
        args.eval_output.parent.mkdir(parents=True, exist_ok=True)
        args.dev_output.write_text("\n".join(dev_ids) + "\n", encoding="utf-8")
        args.eval_output.write_text("\n".join(eval_ids) + "\n", encoding="utf-8")
        print(
            f"head_dev_manifest={args.dev_output} rows={len(dev_ids):,} "
            f"sessions={len(dev_groups):,}"
        )
        print(
            f"final_eval_manifest={args.eval_output} rows={len(eval_ids):,} "
            f"sessions={len(eval_groups):,}"
        )


if __name__ == "__main__":
    main()
