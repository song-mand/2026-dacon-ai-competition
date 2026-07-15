"""Diagnose selective use of saved experiment-27 OOF members."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import torch
from safetensors.torch import load_file

from attention_residual_21 import apply_active_bias, evaluation_summary
from galt_action_graph_27 import (
    ACTIONS,
    fixed_macro_f1,
    history_arrays,
    load_training_rows,
    predict_model,
    raw_meta_features,
    reconstruct_attention_oof,
    restore_model,
    validate_current_cache,
)
from mdeberta_06_multimodal import previous_actions, safe_dict


def mask_summary(
    name: str,
    mask: np.ndarray,
    base: np.ndarray,
    raw: np.ndarray,
    calibrated: np.ndarray,
    labels: np.ndarray,
    fold_ids: np.ndarray,
) -> dict[str, float]:
    candidate = base.copy()
    candidate[mask] = calibrated[mask]
    summary = evaluation_summary(labels, base, candidate, fold_ids)
    print(
        f"{name:28s} rows={int(mask.sum()):6,d} delta={summary['delta_macro_f1']:+.6f} "
        f"positive={summary['positive_folds']}/5 fixed={summary['fixed']:4d} broken={summary['broken']:4d} "
        f"folds={[round(value, 5) for value in summary['fold_deltas']]}"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("./data"))
    parser.add_argument("--attention-cache", type=Path, default=Path("./artifacts/cache/attention_residual_21.safetensors"))
    parser.add_argument("--attention-validation", type=Path, default=Path("./artifacts/attention_residual_21_validation.joblib"))
    parser.add_argument("--current-cache", type=Path, default=Path("./artifacts/cache/galt_current_27.safetensors"))
    parser.add_argument("--artifact", type=Path, default=Path("./artifacts/galt_action_graph_27_validation.joblib"))
    parser.add_argument("--batch-size", type=int, default=2048)
    args = parser.parse_args()

    samples, labels, groups = load_training_rows(args.data_dir, None)
    artifact = joblib.load(args.artifact)
    settings = artifact["settings"]
    validate_current_cache(samples, args.current_cache, int(settings["current_max_length"]))
    current = load_file(args.current_cache, device="cpu")["current"]
    base, fold_ids, splits = reconstruct_attention_oof(
        samples, labels, groups, args.attention_cache, args.attention_validation,
        int(settings["folds"]), int(settings["seed"]), args.batch_size,
    )
    actions, statuses, action_mask = history_arrays(samples, int(settings["max_actions"]))
    meta = raw_meta_features(samples)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    features = {
        "current": current.to(device),
        "actions": actions.to(device),
        "statuses": statuses.to(device),
        "action_mask": action_mask.to(device),
        "meta": meta.to(device),
        "base_logits": torch.from_numpy(base).to(device),
    }
    raw = base.copy()
    for fold, (_, valid_rows) in enumerate(splits):
        member = artifact["members"][fold]
        model = restore_model(member["state"], settings).to(device).eval()
        logits, _ = predict_model(
            model, features, valid_rows,
            torch.from_numpy(member["meta_mean"]),
            torch.from_numpy(member["meta_std"]), args.batch_size,
        )
        raw[valid_rows] = logits
        del model
    calibrated = apply_active_bias(
        raw, base, np.asarray(artifact["class_bias"], dtype=np.float32),
        tuple(settings["protected_indices"]),
    )
    print(
        f"base={fixed_macro_f1(labels, base.argmax(1)):.6f} "
        f"raw={fixed_macro_f1(labels, raw.argmax(1)):.6f} "
        f"calibrated={fixed_macro_f1(labels, calibrated.argmax(1)):.6f}"
    )

    all_rows = np.ones(len(samples), dtype=np.bool_)
    mask_summary("all", all_rows, base, raw, calibrated, labels, fold_ids)
    counts = np.asarray([len(previous_actions(sample)) for sample in samples])
    turn = np.asarray([
        int(safe_dict(sample.get("session_meta")).get("turn_index", 0) or 0)
        for sample in samples
    ])
    source_au = np.asarray([str(sample.get("id", "")).startswith("sess_au") for sample in samples])
    base_pred = base.argmax(axis=1)
    ordered = np.sort(base, axis=1)
    margin = ordered[:, -1] - ordered[:, -2]
    quartiles = np.quantile(margin, [0.25, 0.5, 0.75])

    candidates = {
        "history=0": counts == 0,
        "history=1-2": (counts >= 1) & (counts <= 2),
        "history=3-4": (counts >= 3) & (counts <= 4),
        "history=5+": counts >= 5,
        "turn=0-2": turn <= 2,
        "turn=3-5": (turn >= 3) & (turn <= 5),
        "turn=6-8": (turn >= 6) & (turn <= 8),
        "turn=9+": turn >= 9,
        "source=au": source_au,
        "source=sim": ~source_au,
        "margin=q1(low)": margin <= quartiles[0],
        "margin=q2": (margin > quartiles[0]) & (margin <= quartiles[1]),
        "margin=q3": (margin > quartiles[1]) & (margin <= quartiles[2]),
        "margin=q4(high)": margin > quartiles[2],
    }
    for name, mask in candidates.items():
        mask_summary(name, mask, base, raw, calibrated, labels, fold_ids)

    selected_actions: list[int] = []
    print("base-prediction action masks:")
    for index, action in enumerate(ACTIONS):
        summary = mask_summary(
            f"base={action}", base_pred == index,
            base, raw, calibrated, labels, fold_ids,
        )
        if summary["delta_macro_f1"] > 0 and summary["positive_folds"] >= 3:
            selected_actions.append(index)
    if selected_actions:
        stable_mask = np.isin(base_pred, np.asarray(selected_actions))
        mask_summary(
            "stable-positive actions",
            stable_mask,
            base, raw, calibrated, labels, fold_ids,
        )
        print("selected_actions=", [ACTIONS[index] for index in selected_actions])
        extras = {
            "source=au": source_au,
            "history=1-2": (counts >= 1) & (counts <= 2),
            "turn=9+": turn >= 9,
            "margin=q1": margin <= quartiles[0],
        }
        print("stable-action combinations:")
        for name, extra in extras.items():
            mask_summary(
                f"stable OR {name}", stable_mask | extra,
                base, raw, calibrated, labels, fold_ids,
            )
            mask_summary(
                f"stable AND {name}", stable_mask & extra,
                base, raw, calibrated, labels, fold_ids,
            )
        mask_summary(
            "stable OR au OR hist1-2",
            stable_mask | source_au | ((counts >= 1) & (counts <= 2)),
            base, raw, calibrated, labels, fold_ids,
        )


if __name__ == "__main__":
    main()
