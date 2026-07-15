"""Experiment 25: independent hard-negative OvR specialists for inspect actions.

Each of the four weak file-inspection actions gets its own optimizer, session-
disjoint inner early stopping and binary objective.  The learned signal is a
residual over experiment-21 class-vs-sibling margins, and final calibration may
independently reject any specialist by assigning it zero weight.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
from safetensors.torch import load_file
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit
from torch import nn

import attention_residual_21 as r21
from mdeberta_06_multimodal import ACTIONS, load_jsonl


TARGET_INDICES = (0, 1, 2, 3)
TARGET_ACTIONS = tuple(ACTIONS[index] for index in TARGET_INDICES)


def membership(values: torch.Tensor, indices: tuple[int, ...]) -> torch.Tensor:
    mask = torch.zeros_like(values, dtype=torch.bool)
    for index in indices:
        mask |= values.eq(index)
    return mask


def group_margins(logits: torch.Tensor) -> torch.Tensor:
    group = logits[:, TARGET_INDICES]
    margins = []
    for local in range(len(TARGET_INDICES)):
        siblings = torch.cat((group[:, :local], group[:, local + 1 :]), dim=1)
        margins.append(group[:, local] - torch.logsumexp(siblings, dim=1))
    return torch.stack(margins, dim=1)


class BinaryActionSpecialist(nn.Module):
    def __init__(
        self,
        fusion_dim: int,
        event_hidden_dim: int,
        hidden_dim: int,
        max_events: int,
        dropout: float,
        local_target: int,
    ) -> None:
        super().__init__()
        self.max_events = max_events
        self.local_target = local_target
        self.fusion_norm = nn.LayerNorm(fusion_dim)
        self.query_projection = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dim),
            nn.GELU(),
        )
        self.event_projection = nn.Linear(event_hidden_dim, hidden_dim)
        self.role_embedding = nn.Embedding(3, hidden_dim, padding_idx=0)
        self.recency_embedding = nn.Embedding(max_events, hidden_dim)
        self.cross_attention = nn.MultiheadAttention(
            hidden_dim, num_heads=4, dropout=0.1, batch_first=True
        )
        self.base_branch = nn.Sequential(
            nn.LayerNorm(len(TARGET_INDICES)),
            nn.Linear(len(TARGET_INDICES), 32),
            nn.GELU(),
        )
        self.hidden = nn.Sequential(
            nn.LayerNorm(hidden_dim * 3 + 32),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 3 + 32, 192),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.direct_residual = nn.Linear(fusion_dim, 1)
        self.deep_residual = nn.Linear(192, 1)
        nn.init.zeros_(self.direct_residual.weight)
        nn.init.zeros_(self.direct_residual.bias)
        nn.init.zeros_(self.deep_residual.weight)
        nn.init.zeros_(self.deep_residual.bias)

    def forward(
        self,
        fusion: torch.Tensor,
        events: torch.Tensor,
        event_roles: torch.Tensor,
        event_mask: torch.Tensor,
        base_logits: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        normalized_fusion = self.fusion_norm(fusion)
        query = self.query_projection(normalized_fusion)
        positions = torch.arange(self.max_events, device=fusion.device).unsqueeze(0)
        event_states = (
            self.event_projection(events)
            + self.role_embedding(event_roles)
            + self.recency_embedding(positions)
        )
        padding = ~event_mask
        safe_padding = padding.clone()
        no_events = padding.all(dim=1)
        safe_padding[no_events, 0] = False
        valid = event_mask.unsqueeze(-1).to(event_states.dtype)
        history = (event_states * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
        attended, _ = self.cross_attention(
            query.unsqueeze(1),
            event_states,
            event_states,
            key_padding_mask=safe_padding,
            need_weights=False,
        )
        history = history * (~no_events).unsqueeze(-1).to(history.dtype)
        attended = attended.squeeze(1) * (~no_events).unsqueeze(-1).to(history.dtype)
        base_group = base_logits[:, TARGET_INDICES]
        centered = base_group - base_group.mean(dim=-1, keepdim=True)
        hidden = self.hidden(
            torch.cat(
                (query, history, attended, self.base_branch(centered)), dim=-1
            )
        )
        residual = (
            self.direct_residual(normalized_fusion)
            + self.deep_residual(hidden)
        ).squeeze(-1)
        margin = group_margins(base_logits)[:, self.local_target]
        return {"binary_logit": margin + residual, "residual": residual}


def make_model(settings: dict[str, Any], local_target: int) -> BinaryActionSpecialist:
    return BinaryActionSpecialist(
        int(settings["fusion_dim"]),
        int(settings["event_hidden_dim"]),
        int(settings["hidden_dim"]),
        int(settings["max_events"]),
        float(settings["dropout"]),
        local_target,
    )


def export_model(model: BinaryActionSpecialist) -> dict[str, torch.Tensor]:
    return {
        name: tensor.detach().cpu().to(torch.float16).contiguous()
        for name, tensor in model.state_dict().items()
    }


def restore_model(
    state: dict[str, torch.Tensor], settings: dict[str, Any], local_target: int
) -> BinaryActionSpecialist:
    model = make_model(settings, local_target)
    model.load_state_dict(
        {name: tensor.float() for name, tensor in state.items()}, strict=True
    )
    return model


def routed_group_rows(
    labels: torch.Tensor, base_logits: torch.Tensor, rows: np.ndarray
) -> np.ndarray:
    selected = torch.as_tensor(rows, dtype=torch.long, device=labels.device)
    truth = labels[selected]
    prediction = base_logits[selected].argmax(dim=-1)
    mask = membership(truth, TARGET_INDICES) & membership(prediction, TARGET_INDICES)
    return selected[mask].cpu().numpy()


def best_binary_f1(logits: np.ndarray, targets: np.ndarray) -> tuple[float, float]:
    if len(np.unique(targets)) < 2:
        return 0.0, 0.0
    thresholds = np.unique(
        np.concatenate(
            (
                np.asarray([0.0], dtype=np.float32),
                np.quantile(logits, np.linspace(0.02, 0.98, 97)),
            )
        )
    )
    best_score = -1.0
    best_threshold = 0.0
    for threshold in thresholds:
        score = f1_score(targets, logits >= threshold, zero_division=0)
        if score > best_score:
            best_score = float(score)
            best_threshold = float(threshold)
    return best_score, best_threshold


@torch.no_grad()
def predict_binary_model(
    model: BinaryActionSpecialist,
    features: dict[str, torch.Tensor],
    rows: np.ndarray,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    device = next(model.parameters()).device
    logits = []
    residuals = []
    for start in range(0, len(rows), batch_size):
        selected = torch.as_tensor(
            rows[start : start + batch_size], dtype=torch.long, device=device
        )
        output = model(
            features["fusion"][selected].float(),
            features["events"][selected].float(),
            features["event_roles"][selected].long(),
            features["event_mask"][selected],
            features["base_logits"][selected].float(),
        )
        logits.append(output["binary_logit"].float().cpu().numpy())
        residuals.append(output["residual"].float().cpu().numpy())
    return np.concatenate(logits), np.concatenate(residuals)


def train_one_specialist(
    features: dict[str, torch.Tensor],
    labels: torch.Tensor,
    labels_numpy: np.ndarray,
    session_groups: np.ndarray,
    outer_train_rows: np.ndarray,
    settings: dict[str, Any],
    args: argparse.Namespace,
    local_target: int,
    seed: int,
) -> tuple[BinaryActionSpecialist, dict[str, Any]]:
    device = labels.device
    global_target = TARGET_INDICES[local_target]
    eligible = routed_group_rows(labels, features["base_logits"], outer_train_rows)
    binary = (labels_numpy[eligible] == global_target).astype(np.int64)
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=args.inner_valid_size,
        random_state=seed,
    )
    inner_train_position, inner_valid_position = next(
        splitter.split(eligible, binary, groups=session_groups[eligible])
    )
    train_rows = eligible[inner_train_position]
    valid_rows = eligible[inner_valid_position]
    train_binary = (labels_numpy[train_rows] == global_target).astype(np.float32)
    positives = max(1, int(train_binary.sum()))
    negatives = max(1, len(train_binary) - positives)
    pos_weight = torch.tensor(negatives / positives, dtype=torch.float32, device=device)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = make_model(settings, local_target).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    steps_per_epoch = math.ceil(len(train_rows) / args.batch_size)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, steps_per_epoch * args.epochs)
    )
    train_tensor = torch.as_tensor(train_rows, dtype=torch.long, device=device)
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    best_score = -1.0
    best_threshold = 0.0
    stale = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        permutation = train_tensor[torch.randperm(len(train_tensor), device=device)]
        total_loss = 0.0
        batches = 0
        for start in range(0, len(permutation), args.batch_size):
            selected = permutation[start : start + args.batch_size]
            optimizer.zero_grad(set_to_none=True)
            output = model(
                features["fusion"][selected].float(),
                features["events"][selected].float(),
                features["event_roles"][selected].long(),
                features["event_mask"][selected],
                features["base_logits"][selected].float(),
            )
            targets = labels[selected].eq(global_target).float()
            per_row = nn.functional.binary_cross_entropy_with_logits(
                output["binary_logit"],
                targets,
                pos_weight=pos_weight,
                reduction="none",
            )
            base_prediction = features["base_logits"][selected].argmax(dim=-1)
            hard = base_prediction.ne(labels[selected])
            sample_weight = 1.0 + hard.float() * (args.hard_negative_weight - 1.0)
            loss = (per_row * sample_weight).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            scheduler.step()
            total_loss += float(loss.detach())
            batches += 1

        model.eval()
        valid_logits, _ = predict_binary_model(
            model, features, valid_rows, args.inference_batch_size
        )
        valid_targets = (labels_numpy[valid_rows] == global_target).astype(np.int64)
        score, threshold = best_binary_f1(valid_logits, valid_targets)
        if score > best_score + 1e-6:
            best_score = score
            best_threshold = threshold
            best_epoch = epoch
            best_state = export_model(model)
            stale = 0
        else:
            stale += 1
        if epoch == 1 or epoch == args.epochs or epoch % args.log_epochs == 0:
            print(
                f"ovr_action={ACTIONS[global_target]} epoch={epoch}/{args.epochs} "
                f"train={len(train_rows):,} inner_valid={len(valid_rows):,} "
                f"loss={total_loss/max(1,batches):.5f} binary_f1={score:.5f} "
                f"best={best_score:.5f}@{best_epoch} lr={scheduler.get_last_lr()[0]:.3e}"
            )
        if epoch >= args.min_epochs and stale >= args.patience:
            print(
                f"ovr_early_stop action={ACTIONS[global_target]} epoch={epoch} "
                f"best_epoch={best_epoch}"
            )
            break
    if best_state is None:
        raise RuntimeError("Binary specialist failed to produce a checkpoint")
    best_model = restore_model(best_state, settings, local_target).to(device).eval()
    metadata = {
        "action": ACTIONS[global_target],
        "global_target": global_target,
        "train_rows": len(train_rows),
        "inner_valid_rows": len(valid_rows),
        "best_epoch": best_epoch,
        "best_binary_f1": best_score,
        "best_threshold": best_threshold,
        "positive_rows": positives,
        "negative_rows": negatives,
    }
    return best_model, metadata


@torch.no_grad()
def reconstruct_model21_oof(
    labels: np.ndarray,
    groups: np.ndarray,
    raw_cached: dict[str, torch.Tensor],
    artifact: dict[str, Any],
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
    states = artifact.get("model_states", [])
    if tuple(artifact.get("actions", ())) != tuple(ACTIONS) or len(states) < 2:
        raise ValueError("Invalid experiment-21 validation artifact")
    settings = artifact["settings"]
    fold_ids, splits = r21.fold_splits(
        labels, groups, len(states), int(settings.get("seed", 42))
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw_features = {
        name: raw_cached[name].to(device)
        for name in ("fusion", "events", "event_roles", "event_mask", "base_logits")
    }
    oof = raw_cached["base_logits"].float().numpy()
    for fold, ((_, valid_rows), state) in enumerate(zip(splits, states, strict=True), start=1):
        model = r21.restore_model(state, settings).to(device).eval()
        logits, gates = r21.predict_adapter(model, raw_features, valid_rows, batch_size)
        oof[valid_rows] = logits
        print(
            f"base21_oof_fold={fold}/{len(states)} valid={len(valid_rows):,} "
            f"mean_gate={gates.mean():.4f}"
        )
        del model
    oof = r21.apply_active_bias(
        oof,
        raw_cached["base_logits"].float().numpy(),
        np.asarray(artifact["class_bias"], dtype=np.float32),
        tuple(int(value) for value in settings["protected_indices"]),
    )
    print(f"base21_oof_macro_f1={r21.fixed_macro_f1(labels, oof.argmax(axis=1)):.6f}")
    return oof, fold_ids, splits


def apply_ovr_residuals(
    base_logits: np.ndarray,
    residuals: np.ndarray,
    alphas: np.ndarray,
    biases: np.ndarray,
) -> np.ndarray:
    output = base_logits.copy()
    base_prediction = base_logits.argmax(axis=1)
    active = np.isin(base_prediction, np.asarray(TARGET_INDICES))
    if not active.any():
        return output
    index_array = np.asarray(TARGET_INDICES, dtype=np.int64)
    base_group = base_logits[np.ix_(active, index_array)]
    candidate = base_group + residuals[active] * alphas[None, :] + biases[None, :]
    anchored = candidate - candidate.max(axis=1, keepdims=True) + base_group.max(
        axis=1, keepdims=True
    )
    output[np.ix_(active, index_array)] = anchored
    return output


def tune_ovr_calibration(
    base_logits: np.ndarray,
    residuals: np.ndarray,
    labels: np.ndarray,
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray, float]:
    alpha_values = np.arange(
        0.0,
        args.alpha_max + args.alpha_step * 0.5,
        args.alpha_step,
        dtype=np.float32,
    )
    bias_values = np.arange(
        -args.calibration_max_abs,
        args.calibration_max_abs + args.calibration_step * 0.5,
        args.calibration_step,
        dtype=np.float32,
    )
    alphas = np.zeros(len(TARGET_INDICES), dtype=np.float32)
    biases = np.zeros(len(TARGET_INDICES), dtype=np.float32)
    best = r21.fixed_macro_f1(labels, base_logits.argmax(axis=1))
    for value in alpha_values[1:]:
        trial = np.full(len(TARGET_INDICES), value, dtype=np.float32)
        score = r21.fixed_macro_f1(
            labels,
            apply_ovr_residuals(base_logits, residuals, trial, biases).argmax(axis=1),
        )
        if score > best + 1e-10:
            best = score
            alphas = trial
    for _ in range(args.calibration_rounds):
        changed = False
        for local in range(len(TARGET_INDICES)):
            original = float(alphas[local])
            best_value = original
            best_score = best
            for value in alpha_values:
                alphas[local] = value
                score = r21.fixed_macro_f1(
                    labels,
                    apply_ovr_residuals(
                        base_logits, residuals, alphas, biases
                    ).argmax(axis=1),
                )
                if score > best_score + 1e-10:
                    best_score = score
                    best_value = float(value)
            alphas[local] = best_value
            if best_value != original:
                changed = True
                best = best_score
        for local in range(len(TARGET_INDICES)):
            if alphas[local] <= 0:
                biases[local] = 0.0
                continue
            original = float(biases[local])
            best_value = original
            best_score = best
            for value in bias_values:
                biases[local] = value
                score = r21.fixed_macro_f1(
                    labels,
                    apply_ovr_residuals(
                        base_logits, residuals, alphas, biases
                    ).argmax(axis=1),
                )
                if score > best_score + 1e-10:
                    best_score = score
                    best_value = float(value)
            biases[local] = best_value
            if best_value != original:
                changed = True
                best = best_score
        if not changed:
            break
    if (alphas > 0).any():
        active_bias = biases[alphas > 0]
        biases[alphas > 0] -= active_bias.mean()
    calibrated = apply_ovr_residuals(base_logits, residuals, alphas, biases)
    return alphas, biases, r21.fixed_macro_f1(labels, calibrated.argmax(axis=1))


def settings_from_args(
    args: argparse.Namespace, metadata: dict[str, Any]
) -> dict[str, Any]:
    return {
        "fusion_dim": int(metadata["fusion_dim"]),
        "event_hidden_dim": int(metadata["event_hidden_dim"]),
        "max_events": int(metadata["max_events"]),
        "hidden_dim": args.hidden_dim,
        "dropout": args.dropout,
        "target_actions": list(TARGET_ACTIONS),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "hard_negative_weight": args.hard_negative_weight,
        "inner_valid_size": args.inner_valid_size,
        "seed": args.seed,
    }


def validation_reports(
    labels: np.ndarray,
    base_logits: np.ndarray,
    final_logits: np.ndarray,
    binary_logits: np.ndarray,
) -> dict[str, Any]:
    base_prediction = base_logits.argmax(axis=1)
    final_prediction = final_logits.argmax(axis=1)
    true_group = np.isin(labels, np.asarray(TARGET_INDICES))
    routed = np.isin(base_prediction, np.asarray(TARGET_INDICES))
    conditional = true_group & routed
    binary = {}
    for local, global_index in enumerate(TARGET_INDICES):
        rows = conditional
        targets = (labels[rows] == global_index).astype(np.int64)
        score, threshold = best_binary_f1(binary_logits[rows, local], targets)
        binary[ACTIONS[global_index]] = {
            "binary_f1": score,
            "threshold": threshold,
            "positives": int(targets.sum()),
            "rows": int(rows.sum()),
        }
    untouched = ~routed
    return {
        "routing_recall": float(routed[true_group].mean()),
        "routing_precision": float(true_group[routed].mean()),
        "base_conditional_accuracy": float(
            (base_prediction[conditional] == labels[conditional]).mean()
        ),
        "final_conditional_accuracy": float(
            (final_prediction[conditional] == labels[conditional]).mean()
        ),
        "changes": int((base_prediction[routed] != final_prediction[routed]).sum()),
        "fixed": int(
            (
                (base_prediction[routed] != labels[routed])
                & (final_prediction[routed] == labels[routed])
            ).sum()
        ),
        "broken": int(
            (
                (base_prediction[routed] == labels[routed])
                & (final_prediction[routed] != labels[routed])
            ).sum()
        ),
        "untouched_rows": int(untouched.sum()),
        "untouched_prediction_changes": int(
            (base_prediction[untouched] != final_prediction[untouched]).sum()
        ),
        "binary": binary,
    }


def validate(args: argparse.Namespace) -> None:
    started = time.monotonic()
    samples, labels, session_groups = r21.load_training_rows(args.data_dir, None)
    metadata = r21.validate_cache(samples, args.raw_cache)
    raw_cached = load_file(args.raw_cache, device="cpu")
    base21_artifact = joblib.load(args.base21_validation)
    base21_logits, fold_ids, splits = reconstruct_model21_oof(
        labels,
        session_groups,
        raw_cached,
        base21_artifact,
        args.inference_batch_size,
    )
    if len(splits) != args.folds:
        raise ValueError("Experiment-25 folds must match experiment-21 members")
    if int(base21_artifact["settings"].get("seed", 42)) != args.seed:
        raise ValueError("Experiment-25 seed must match experiment-21 seed")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    features = {
        "fusion": raw_cached["fusion"].to(device),
        "events": raw_cached["events"].to(device),
        "event_roles": raw_cached["event_roles"].to(device),
        "event_mask": raw_cached["event_mask"].to(device),
        "base_logits": torch.from_numpy(base21_logits).to(device),
    }
    label_tensor = torch.from_numpy(labels).to(device)
    settings = settings_from_args(args, metadata)
    oof_residuals = np.zeros((len(labels), len(TARGET_INDICES)), dtype=np.float32)
    fold_states: list[dict[str, dict[str, torch.Tensor]]] = []
    training_reports = []
    for fold, (outer_train_rows, valid_rows) in enumerate(splits, start=1):
        state_by_action: dict[str, dict[str, torch.Tensor]] = {}
        fold_report = {}
        for local, global_index in enumerate(TARGET_INDICES):
            model, report = train_one_specialist(
                features,
                label_tensor,
                labels,
                session_groups,
                outer_train_rows,
                settings,
                args,
                local,
                args.seed + fold * 1000 + local * 100,
            )
            _, residual = predict_binary_model(
                model, features, valid_rows, args.inference_batch_size
            )
            oof_residuals[valid_rows, local] = residual
            state_by_action[ACTIONS[global_index]] = export_model(model)
            fold_report[ACTIONS[global_index]] = report
            del model
        fold_states.append(state_by_action)
        training_reports.append(fold_report)
        print(
            f"ovr_oof_fold={fold}/{len(splits)} train={len(outer_train_rows):,} "
            f"valid={len(valid_rows):,}"
        )
    base_margin_numpy = group_margins(torch.from_numpy(base21_logits)).numpy()
    binary_logits = base_margin_numpy + oof_residuals
    alphas, biases, _ = tune_ovr_calibration(
        base21_logits, oof_residuals, labels, args
    )
    final_logits = apply_ovr_residuals(
        base21_logits, oof_residuals, alphas, biases
    )
    summary = r21.evaluation_summary(labels, base21_logits, final_logits, fold_ids)
    reports = validation_reports(
        labels, base21_logits, final_logits, binary_logits
    )
    untouched_ok = reports["untouched_prediction_changes"] == 0
    selected_actions = [
        TARGET_ACTIONS[local]
        for local, alpha in enumerate(alphas)
        if alpha > 0
    ]
    approved = bool(
        selected_actions
        and summary["delta_macro_f1"] >= args.min_oof_gain
        and summary["positive_folds"] >= args.required_positive_folds
        and summary["fixed"] > summary["broken"]
        and untouched_ok
    )
    r21.print_summary(summary)
    print(
        f"inspect_conditional base={reports['base_conditional_accuracy']:.6f} "
        f"final={reports['final_conditional_accuracy']:.6f} "
        f"changes={reports['changes']} fixed={reports['fixed']} broken={reports['broken']}"
    )
    print(
        f"ovr_alphas={alphas.round(3).tolist()} biases={biases.round(3).tolist()} "
        f"selected={selected_actions}"
    )
    print("binary_oof=" + json.dumps(reports["binary"], ensure_ascii=False))
    print(
        f"quality_gate={'PASS' if approved else 'FAIL'} "
        f"required_delta={args.min_oof_gain:.6f} untouched_ok={untouched_ok}"
    )
    artifact = {
        "schema_version": 1,
        "experiment": "25_independent_hard_negative_ovr_inspect",
        "actions": ACTIONS,
        "target_actions": TARGET_ACTIONS,
        "approved": approved,
        "trained_on_full": False,
        "base_experiment": 21,
        "settings": settings,
        "fold_states": fold_states,
        "alphas": alphas,
        "biases": biases,
        "selected_actions": selected_actions,
        "oof": summary,
        "inspect_report": reports,
        "training_reports": training_reports,
    }
    args.validation_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, args.validation_out, compress=3)
    metrics = {
        **artifact,
        "fold_states": f"{len(fold_states)} folds x {len(TARGET_INDICES)} specialists",
    }
    args.validation_out.with_suffix(".metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    print(
        f"validation_artifact_saved={args.validation_out} size_mb="
        f"{args.validation_out.stat().st_size/(1024*1024):.1f} "
        f"elapsed_min={(time.monotonic()-started)/60:.1f}"
    )


def promote(args: argparse.Namespace) -> None:
    artifact = joblib.load(args.validation_out)
    if not artifact.get("approved", False) and not args.allow_unapproved:
        raise RuntimeError(
            "Experiment 25 did not pass its OOF gate. Set ALLOW_UNAPPROVED_25=1 "
            "only for a diagnostic submission."
        )
    artifact["trained_on_full"] = True
    artifact["training_strategy"] = "five_session_crossfit_independent_ovr_ensemble"
    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, args.model_out, compress=3)
    print(
        f"model_promoted={args.model_out} selected={artifact['selected_actions']} "
        f"approved={artifact['approved']}"
    )


@torch.no_grad()
def ensemble_residuals(
    features: dict[str, torch.Tensor], artifact: dict[str, Any], batch_size: int
) -> np.ndarray:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_features = {name: tensor.to(device) for name, tensor in features.items()}
    rows = np.arange(len(features["fusion"]))
    output = np.zeros((len(rows), len(TARGET_INDICES)), dtype=np.float32)
    for local, action in enumerate(TARGET_ACTIONS):
        members = []
        for fold_states in artifact["fold_states"]:
            model = restore_model(
                fold_states[action], artifact["settings"], local
            ).to(device).eval()
            _, residual = predict_binary_model(
                model, device_features, rows, batch_size
            )
            members.append(residual)
            del model
        output[:, local] = np.mean(members, axis=0, dtype=np.float32)
    return output


def write_submission(args: argparse.Namespace) -> None:
    artifact = joblib.load(args.model_out)
    base21 = joblib.load(args.base21_model)
    if not artifact.get("trained_on_full", False):
        raise ValueError("Prediction requires a promoted experiment-25 artifact")
    if not base21.get("trained_on_full", False):
        raise ValueError("Prediction requires a promoted experiment-21 artifact")
    samples = load_jsonl(args.data_dir / "test.jsonl")
    raw_features = r21.extract_features(
        samples,
        args.base_model_dir,
        args.head_dir,
        args.extract_batch_size,
        int(base21["settings"]["max_events"]),
        base21["settings"].get("correction_weight_override"),
    )
    base_logits = r21.ensemble_logits(
        raw_features, base21, args.inference_batch_size
    )
    features = {
        "fusion": raw_features["fusion"],
        "events": raw_features["events"],
        "event_roles": raw_features["event_roles"],
        "event_mask": raw_features["event_mask"],
        "base_logits": torch.from_numpy(base_logits),
    }
    residuals = ensemble_residuals(features, artifact, args.inference_batch_size)
    logits = apply_ovr_residuals(
        base_logits,
        residuals,
        np.asarray(artifact["alphas"], dtype=np.float32),
        np.asarray(artifact["biases"], dtype=np.float32),
    )
    predictions = logits.argmax(axis=1)
    mapping = {
        str(sample.get("id", "")): ACTIONS[int(prediction)]
        for sample, prediction in zip(samples, predictions, strict=True)
    }
    with (args.data_dir / "sample_submission.csv").open(
        newline="", encoding="utf-8-sig"
    ) as file:
        rows = list(csv.DictReader(file))
    args.submission_out.parent.mkdir(parents=True, exist_ok=True)
    with args.submission_out.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["id", "action"])
        writer.writeheader()
        for row in rows:
            writer.writerow({"id": row["id"], "action": mapping[row["id"]]})
    print(f"submission_saved={args.submission_out} rows={len(rows):,}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("validate", "train-full", "predict"))
    parser.add_argument("--data-dir", type=Path, default=Path("./data"))
    parser.add_argument(
        "--base-model-dir", type=Path, default=Path("./artifacts/mdeberta_08_recency")
    )
    parser.add_argument(
        "--head-dir", type=Path, default=Path("./artifacts/mdeberta_11_cached_reuse")
    )
    parser.add_argument(
        "--raw-cache",
        type=Path,
        default=Path("./artifacts/cache/attention_residual_21.safetensors"),
    )
    parser.add_argument(
        "--base21-validation",
        type=Path,
        default=Path("./artifacts/attention_residual_21_validation.joblib"),
    )
    parser.add_argument(
        "--base21-model",
        type=Path,
        default=Path("./artifacts/attention_residual_21_full.joblib"),
    )
    parser.add_argument(
        "--validation-out",
        type=Path,
        default=Path("./artifacts/ovr_hard_negative_25_validation.joblib"),
    )
    parser.add_argument(
        "--model-out",
        type=Path,
        default=Path("./artifacts/ovr_hard_negative_25_full.joblib"),
    )
    parser.add_argument(
        "--submission-out",
        type=Path,
        default=Path("./output/ovr_hard_negative_25_submission.csv"),
    )
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--required-positive-folds", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--min-epochs", type=int, default=5)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--inner-valid-size", type=float, default=0.10)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--inference-batch-size", type=int, default=2048)
    parser.add_argument("--extract-batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=8e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--hard-negative-weight", type=float, default=2.5)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--alpha-max", type=float, default=1.5)
    parser.add_argument("--alpha-step", type=float, default=0.25)
    parser.add_argument("--calibration-rounds", type=int, default=2)
    parser.add_argument("--calibration-max-abs", type=float, default=0.15)
    parser.add_argument("--calibration-step", type=float, default=0.05)
    parser.add_argument("--min-oof-gain", type=float, default=0.002)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-epochs", type=int, default=2)
    parser.add_argument("--allow-unapproved", action="store_true")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.hidden_dim % 4:
        raise ValueError("--hidden-dim must be divisible by 4")
    if args.folds < 2 or not 1 <= args.required_positive_folds <= args.folds:
        raise ValueError("Invalid fold stability settings")
    if not 0.02 <= args.inner_valid_size <= 0.3:
        raise ValueError("--inner-valid-size must be between 0.02 and 0.3")
    if args.min_epochs > args.epochs:
        raise ValueError("--min-epochs cannot exceed --epochs")


def main() -> None:
    args = parse_args()
    validate_args(args)
    if args.mode == "validate":
        validate(args)
    elif args.mode == "train-full":
        promote(args)
    else:
        write_submission(args)


if __name__ == "__main__":
    main()
