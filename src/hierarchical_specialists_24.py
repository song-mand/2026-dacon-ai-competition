"""Experiment 24: routing-preserving conditional specialists over model 21.

Three specialists only redistribute the winning action inside empirically
validated confusion groups.  The base model's group routing and every row
whose base prediction is outside those groups remain unchanged.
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
from torch import nn

import attention_residual_21 as r21
from mdeberta_06_multimodal import ACTIONS, ACTION_TO_LABEL, load_jsonl


SPECIALIST_GROUPS: dict[str, tuple[int, ...]] = {
    "inspect": (0, 1, 2, 3),
    "execute": (7, 8, 9),
    "decision": (10, 11, 12),
}
SPECIALIZED_INDICES = tuple(
    index for indices in SPECIALIST_GROUPS.values() for index in indices
)
UNTOUCHED_INDICES = tuple(
    index for index in range(len(ACTIONS)) if index not in SPECIALIZED_INDICES
)


def group_action_names() -> dict[str, list[str]]:
    return {
        name: [ACTIONS[index] for index in indices]
        for name, indices in SPECIALIST_GROUPS.items()
    }


def membership(values: torch.Tensor, indices: tuple[int, ...]) -> torch.Tensor:
    mask = torch.zeros_like(values, dtype=torch.bool)
    for index in indices:
        mask |= values.eq(index)
    return mask


class ConditionalSpecialist(nn.Module):
    def __init__(
        self,
        fusion_dim: int,
        event_hidden_dim: int,
        hidden_dim: int,
        max_events: int,
        group_size: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.max_events = max_events
        self.query_projection = nn.Sequential(
            nn.LayerNorm(fusion_dim),
            nn.Linear(fusion_dim, hidden_dim),
            nn.GELU(),
        )
        self.event_projection = nn.Linear(event_hidden_dim, hidden_dim)
        self.role_embedding = nn.Embedding(3, hidden_dim, padding_idx=0)
        self.recency_embedding = nn.Embedding(max_events, hidden_dim)
        event_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=4,
            dim_feedforward=hidden_dim * 2,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.event_encoder = nn.TransformerEncoder(event_layer, num_layers=1)
        self.cross_attention = nn.MultiheadAttention(
            hidden_dim, num_heads=4, dropout=0.1, batch_first=True
        )
        self.base_branch = nn.Sequential(
            nn.LayerNorm(group_size),
            nn.Linear(group_size, 32),
            nn.GELU(),
        )
        self.fusion = nn.Sequential(
            nn.LayerNorm(hidden_dim * 3 + 32),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 3 + 32, 192),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.delta_head = nn.Linear(192, group_size)
        self.gate_head = nn.Linear(192, 1)
        nn.init.zeros_(self.delta_head.weight)
        nn.init.zeros_(self.delta_head.bias)
        nn.init.zeros_(self.gate_head.weight)
        nn.init.constant_(self.gate_head.bias, -1.5)

    def forward(
        self,
        fusion: torch.Tensor,
        events: torch.Tensor,
        event_roles: torch.Tensor,
        event_mask: torch.Tensor,
        base_group_logits: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        query = self.query_projection(fusion)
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
        event_states = self.event_encoder(
            event_states, src_key_padding_mask=safe_padding
        )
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
        centered = base_group_logits - base_group_logits.mean(dim=-1, keepdim=True)
        hidden = self.fusion(
            torch.cat((query, history, attended, self.base_branch(centered)), dim=-1)
        )
        gate = torch.sigmoid(self.gate_head(hidden))
        candidate = base_group_logits + gate * self.delta_head(hidden)
        base_max = base_group_logits.max(dim=-1, keepdim=True).values
        anchored = candidate - candidate.max(dim=-1, keepdim=True).values + base_max
        return anchored, gate


class HierarchicalSpecialists(nn.Module):
    def __init__(
        self,
        fusion_dim: int,
        event_hidden_dim: int,
        hidden_dim: int,
        max_events: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.specialists = nn.ModuleDict(
            {
                name: ConditionalSpecialist(
                    fusion_dim,
                    event_hidden_dim,
                    hidden_dim,
                    max_events,
                    len(indices),
                    dropout,
                )
                for name, indices in SPECIALIST_GROUPS.items()
            }
        )

    def forward(
        self,
        fusion: torch.Tensor,
        events: torch.Tensor,
        event_roles: torch.Tensor,
        event_mask: torch.Tensor,
        base_logits: torch.Tensor,
    ) -> dict[str, Any]:
        output = base_logits.clone()
        base_prediction = base_logits.argmax(dim=-1)
        gates: dict[str, torch.Tensor] = {}
        active: dict[str, torch.Tensor] = {}
        group_logits: dict[str, torch.Tensor] = {}
        for name, indices in SPECIALIST_GROUPS.items():
            index_tensor = torch.as_tensor(indices, dtype=torch.long, device=base_logits.device)
            original = base_logits.index_select(1, index_tensor)
            conditional, gate = self.specialists[name](
                fusion, events, event_roles, event_mask, original
            )
            mask = membership(base_prediction, indices)
            output[:, index_tensor] = torch.where(mask.unsqueeze(-1), conditional, original)
            gates[name] = gate
            active[name] = mask
            group_logits[name] = conditional
        return {
            "logits": output,
            "gates": gates,
            "active": active,
            "group_logits": group_logits,
        }


def make_model(settings: dict[str, Any]) -> HierarchicalSpecialists:
    return HierarchicalSpecialists(
        int(settings["fusion_dim"]),
        int(settings["event_hidden_dim"]),
        int(settings["hidden_dim"]),
        int(settings["max_events"]),
        float(settings["dropout"]),
    )


def export_model(model: HierarchicalSpecialists) -> dict[str, torch.Tensor]:
    return {
        name: tensor.detach().cpu().to(torch.float16).contiguous()
        for name, tensor in model.state_dict().items()
    }


def restore_model(
    state: dict[str, torch.Tensor], settings: dict[str, Any]
) -> HierarchicalSpecialists:
    model = make_model(settings)
    model.load_state_dict(
        {name: tensor.float() for name, tensor in state.items()}, strict=True
    )
    return model


def local_class_weights(
    labels: np.ndarray,
    rows: np.ndarray,
    indices: tuple[int, ...],
    mode: str,
) -> torch.Tensor:
    lookup = {global_index: local for local, global_index in enumerate(indices)}
    local = np.asarray(
        [lookup[int(label)] for label in labels[rows] if int(label) in lookup],
        dtype=np.int64,
    )
    counts = np.bincount(local, minlength=len(indices)).astype(np.float64)
    weights = len(local) / (len(indices) * np.maximum(counts, 1.0))
    if mode == "none":
        weights[:] = 1.0
    elif mode == "sqrt_balanced":
        weights = np.sqrt(weights)
    weights /= weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def specialist_loss(
    output: dict[str, Any],
    base_logits: torch.Tensor,
    labels: torch.Tensor,
    weights: dict[str, torch.Tensor],
    args: argparse.Namespace,
) -> tuple[torch.Tensor, dict[str, float]]:
    losses = []
    parts: dict[str, float] = {}
    for name, indices in SPECIALIST_GROUPS.items():
        true_group = membership(labels, indices)
        active = true_group & output["active"][name]
        if not active.any():
            continue
        index_tensor = torch.as_tensor(indices, dtype=torch.long, device=labels.device)
        mapping = torch.full(
            (len(ACTIONS),), -1, dtype=torch.long, device=labels.device
        )
        mapping[index_tensor] = torch.arange(len(indices), device=labels.device)
        targets = mapping[labels[active]]
        final_local = output["logits"][active].index_select(1, index_tensor)
        base_local = base_logits[active].index_select(1, index_tensor)
        action = nn.functional.cross_entropy(
            final_local,
            targets,
            weight=weights[name],
            label_smoothing=args.label_smoothing,
        )
        correct_base = base_logits[active].argmax(dim=-1).eq(labels[active])
        if correct_base.any():
            stability = nn.functional.kl_div(
                nn.functional.log_softmax(final_local[correct_base], dim=-1),
                nn.functional.softmax(base_local[correct_base], dim=-1),
                reduction="batchmean",
            )
        else:
            stability = final_local.sum() * 0.0
        group_loss = action + args.distill_weight * stability
        losses.append(group_loss)
        parts[f"{name}_action"] = float(action.detach())
        parts[f"{name}_stability"] = float(stability.detach())
    if not losses:
        zero = output["logits"].sum() * 0.0
        return zero, parts
    return torch.stack(losses).mean(), parts


def eligible_training_rows(
    labels: torch.Tensor, base_logits: torch.Tensor, rows: np.ndarray
) -> np.ndarray:
    selected = torch.as_tensor(rows, dtype=torch.long, device=labels.device)
    truth = labels[selected]
    prediction = base_logits[selected].argmax(dim=-1)
    eligible = torch.zeros_like(truth, dtype=torch.bool)
    for indices in SPECIALIST_GROUPS.values():
        eligible |= membership(truth, indices) & membership(prediction, indices)
    return selected[eligible].cpu().numpy()


def train_fold_model(
    features: dict[str, torch.Tensor],
    labels: torch.Tensor,
    labels_numpy: np.ndarray,
    train_rows: np.ndarray,
    settings: dict[str, Any],
    args: argparse.Namespace,
    seed: int,
) -> HierarchicalSpecialists:
    device = labels.device
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = make_model(settings).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    eligible = eligible_training_rows(labels, features["base_logits"], train_rows)
    if not len(eligible):
        raise RuntimeError("No routed specialist rows in training fold")
    steps_per_epoch = math.ceil(len(eligible) / args.batch_size)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, steps_per_epoch * args.epochs)
    )
    group_weights = {
        name: local_class_weights(labels_numpy, train_rows, indices, args.class_weight).to(device)
        for name, indices in SPECIALIST_GROUPS.items()
    }
    indices_tensor = torch.as_tensor(eligible, dtype=torch.long, device=device)
    for epoch in range(1, args.epochs + 1):
        model.train()
        permutation = indices_tensor[
            torch.randperm(len(indices_tensor), device=device)
        ]
        totals: dict[str, float] = {"loss": 0.0}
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
            loss, parts = specialist_loss(
                output,
                features["base_logits"][selected].float(),
                labels[selected],
                group_weights,
                args,
            )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            scheduler.step()
            totals["loss"] += float(loss.detach())
            for name, value in parts.items():
                totals[name] = totals.get(name, 0.0) + value
            batches += 1
        if epoch == 1 or epoch == args.epochs or epoch % args.log_epochs == 0:
            print(
                f"specialist_epoch={epoch}/{args.epochs} eligible={len(eligible):,} "
                + " ".join(
                    f"{name}={value/max(1,batches):.5f}"
                    for name, value in totals.items()
                )
                + f" lr={scheduler.get_last_lr()[0]:.3e}"
            )
    return model.eval()


@torch.no_grad()
def predict_model(
    model: HierarchicalSpecialists,
    features: dict[str, torch.Tensor],
    rows: np.ndarray,
    batch_size: int,
) -> tuple[np.ndarray, dict[str, float]]:
    device = next(model.parameters()).device
    logits = []
    gate_values: dict[str, list[np.ndarray]] = {
        name: [] for name in SPECIALIST_GROUPS
    }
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
        logits.append(output["logits"].float().cpu().numpy())
        for name in SPECIALIST_GROUPS:
            active = output["active"][name]
            if active.any():
                gate_values[name].append(
                    output["gates"][name][active].float().cpu().numpy()
                )
    means = {
        name: float(np.concatenate(values).mean()) if values else 0.0
        for name, values in gate_values.items()
    }
    return np.concatenate(logits), means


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
    print(
        f"base21_oof_macro_f1={r21.fixed_macro_f1(labels, oof.argmax(axis=1)):.6f}"
    )
    return oof, fold_ids, splits


def apply_group_biases(
    logits: np.ndarray,
    base_logits: np.ndarray,
    biases: dict[str, np.ndarray],
) -> np.ndarray:
    output = logits.copy()
    base_prediction = base_logits.argmax(axis=1)
    for name, indices in SPECIALIST_GROUPS.items():
        index_array = np.asarray(indices, dtype=np.int64)
        active = np.isin(base_prediction, index_array)
        if not active.any():
            continue
        local = output[np.ix_(active, index_array)] + biases[name][None, :]
        base_local = base_logits[np.ix_(active, index_array)]
        anchored = local - local.max(axis=1, keepdims=True) + base_local.max(
            axis=1, keepdims=True
        )
        output[np.ix_(active, index_array)] = anchored
    return output


def tune_group_biases(
    logits: np.ndarray,
    base_logits: np.ndarray,
    labels: np.ndarray,
    args: argparse.Namespace,
) -> tuple[dict[str, np.ndarray], float]:
    biases = {
        name: np.zeros(len(indices), dtype=np.float32)
        for name, indices in SPECIALIST_GROUPS.items()
    }
    best = r21.fixed_macro_f1(
        labels, apply_group_biases(logits, base_logits, biases).argmax(axis=1)
    )
    values = np.arange(
        -args.calibration_max_abs,
        args.calibration_max_abs + args.calibration_step * 0.5,
        args.calibration_step,
        dtype=np.float32,
    )
    for _ in range(args.calibration_rounds):
        changed = False
        for name, indices in SPECIALIST_GROUPS.items():
            for local_index in range(len(indices)):
                original = float(biases[name][local_index])
                best_value = original
                best_score = best
                for value in values:
                    biases[name][local_index] = value
                    candidate = apply_group_biases(
                        logits, base_logits, biases
                    ).argmax(axis=1)
                    score = r21.fixed_macro_f1(labels, candidate)
                    if score > best_score + 1e-10:
                        best_score = score
                        best_value = float(value)
                biases[name][local_index] = best_value
                if best_value != original:
                    changed = True
                    best = best_score
        if not changed:
            break
    for name in biases:
        biases[name] -= biases[name].mean()
    final = apply_group_biases(logits, base_logits, biases)
    return biases, r21.fixed_macro_f1(labels, final.argmax(axis=1))


def group_report(
    labels: np.ndarray, base_logits: np.ndarray, final_logits: np.ndarray
) -> dict[str, Any]:
    base_prediction = base_logits.argmax(axis=1)
    final_prediction = final_logits.argmax(axis=1)
    report = {}
    for name, indices in SPECIALIST_GROUPS.items():
        true_group = np.isin(labels, np.asarray(indices))
        routed = np.isin(base_prediction, np.asarray(indices))
        conditional = true_group & routed
        active_count = int(routed.sum())
        report[name] = {
            "actions": [ACTIONS[index] for index in indices],
            "true_rows": int(true_group.sum()),
            "active_rows": active_count,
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
        }
    untouched = ~np.isin(base_prediction, np.asarray(SPECIALIZED_INDICES))
    report["untouched"] = {
        "actions": [ACTIONS[index] for index in UNTOUCHED_INDICES],
        "rows": int(untouched.sum()),
        "prediction_changes": int(
            (base_prediction[untouched] != final_prediction[untouched]).sum()
        ),
    }
    return report


def print_group_report(report: dict[str, Any]) -> None:
    print("specialist_group_report:")
    for name in SPECIALIST_GROUPS:
        row = report[name]
        print(
            f"  {name:10s} routing_recall={row['routing_recall']:.4f} "
            f"routing_precision={row['routing_precision']:.4f} "
            f"base_cond_acc={row['base_conditional_accuracy']:.4f} "
            f"final_cond_acc={row['final_conditional_accuracy']:.4f} "
            f"changes={row['changes']} fixed={row['fixed']} broken={row['broken']}"
        )
    print(
        f"  untouched rows={report['untouched']['rows']:,} "
        f"prediction_changes={report['untouched']['prediction_changes']}"
    )


def settings_from_args(
    args: argparse.Namespace, metadata: dict[str, Any]
) -> dict[str, Any]:
    return {
        "fusion_dim": int(metadata["fusion_dim"]),
        "event_hidden_dim": int(metadata["event_hidden_dim"]),
        "max_events": int(metadata["max_events"]),
        "hidden_dim": args.hidden_dim,
        "dropout": args.dropout,
        "groups": group_action_names(),
        "untouched_actions": [ACTIONS[index] for index in UNTOUCHED_INDICES],
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "label_smoothing": args.label_smoothing,
        "class_weight": args.class_weight,
        "distill_weight": args.distill_weight,
        "seed": args.seed,
    }


def validate(args: argparse.Namespace) -> None:
    started = time.monotonic()
    samples, labels, groups = r21.load_training_rows(args.data_dir, args.limit)
    metadata = r21.validate_cache(samples, args.raw_cache)
    raw_cached = load_file(args.raw_cache, device="cpu")
    base21_artifact = joblib.load(args.base21_validation)
    base21_logits, fold_ids, splits = reconstruct_model21_oof(
        labels,
        groups,
        raw_cached,
        base21_artifact,
        args.inference_batch_size,
    )
    if len(splits) != args.folds:
        raise ValueError("Experiment-24 folds must match experiment-21 members")
    if int(base21_artifact["settings"].get("seed", 42)) != args.seed:
        raise ValueError("Experiment-24 seed must match experiment-21 seed")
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
    oof_logits = base21_logits.copy()
    model_states: list[dict[str, torch.Tensor]] = []
    gate_means: list[dict[str, float]] = []
    for fold, (train_rows, valid_rows) in enumerate(splits, start=1):
        model = train_fold_model(
            features,
            label_tensor,
            labels,
            train_rows,
            settings,
            args,
            args.seed + fold * 1000,
        )
        logits, gates = predict_model(
            model, features, valid_rows, args.inference_batch_size
        )
        oof_logits[valid_rows] = logits
        gate_means.append(gates)
        model_states.append(export_model(model))
        print(
            f"specialist_oof_fold={fold}/{len(splits)} train={len(train_rows):,} "
            f"valid={len(valid_rows):,} gates={json.dumps(gates)}"
        )
        del model
    raw_summary = r21.evaluation_summary(labels, base21_logits, oof_logits, fold_ids)
    print(
        f"uncalibrated_specialist_delta={raw_summary['delta_macro_f1']:+.6f} "
        f"changes={raw_summary['changes']} fixed={raw_summary['fixed']} "
        f"broken={raw_summary['broken']}"
    )
    biases, _ = tune_group_biases(oof_logits, base21_logits, labels, args)
    calibrated = apply_group_biases(oof_logits, base21_logits, biases)
    summary = r21.evaluation_summary(labels, base21_logits, calibrated, fold_ids)
    groups_summary = group_report(labels, base21_logits, calibrated)
    untouched_ok = groups_summary["untouched"]["prediction_changes"] == 0
    approved = bool(
        summary["delta_macro_f1"] >= args.min_oof_gain
        and summary["positive_folds"] >= args.required_positive_folds
        and summary["fixed"] > summary["broken"]
        and untouched_ok
    )
    r21.print_summary(summary)
    print_group_report(groups_summary)
    print(
        "group_biases="
        + json.dumps(
            {name: values.round(3).tolist() for name, values in biases.items()}
        )
    )
    print(
        f"quality_gate={'PASS' if approved else 'FAIL'} "
        f"required_delta={args.min_oof_gain:.6f} untouched_ok={untouched_ok}"
    )
    artifact = {
        "schema_version": 1,
        "experiment": "24_routing_preserving_hierarchical_specialists",
        "actions": ACTIONS,
        "groups": group_action_names(),
        "approved": approved,
        "trained_on_full": False,
        "limited": args.limit is not None,
        "base_experiment": 21,
        "settings": settings,
        "model_states": model_states,
        "group_biases": biases,
        "oof_uncalibrated": raw_summary,
        "oof": summary,
        "group_report": groups_summary,
        "gate_means": gate_means,
    }
    args.validation_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, args.validation_out, compress=3)
    metrics = {**artifact, "model_states": f"{len(model_states)} fold models"}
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
    if artifact.get("limited", False):
        raise RuntimeError("A LIMIT validation artifact cannot be promoted")
    if not artifact.get("approved", False) and not args.allow_unapproved:
        raise RuntimeError(
            "Experiment 24 did not pass its OOF gate. Set ALLOW_UNAPPROVED_24=1 "
            "only for a diagnostic submission."
        )
    artifact["trained_on_full"] = True
    artifact["training_strategy"] = "five_session_crossfit_conditional_specialists"
    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, args.model_out, compress=3)
    print(
        f"model_promoted={args.model_out} members={len(artifact['model_states'])} "
        f"approved={artifact['approved']}"
    )


@torch.no_grad()
def ensemble_logits(
    features: dict[str, torch.Tensor], artifact: dict[str, Any], batch_size: int
) -> np.ndarray:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_features = {name: tensor.to(device) for name, tensor in features.items()}
    rows = np.arange(len(features["fusion"]))
    members = []
    for state in artifact["model_states"]:
        model = restore_model(state, artifact["settings"]).to(device).eval()
        logits, _ = predict_model(model, device_features, rows, batch_size)
        members.append(logits)
        del model
    averaged = np.mean(members, axis=0, dtype=np.float32)
    return apply_group_biases(
        averaged,
        features["base_logits"].float().numpy(),
        {
            name: np.asarray(values, dtype=np.float32)
            for name, values in artifact["group_biases"].items()
        },
    )


def write_submission(args: argparse.Namespace) -> None:
    artifact = joblib.load(args.model_out)
    base21 = joblib.load(args.base21_model)
    if not artifact.get("trained_on_full", False):
        raise ValueError("Prediction requires a promoted experiment-24 artifact")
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
    logits = ensemble_logits(features, artifact, args.inference_batch_size)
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
        default=Path("./artifacts/hierarchical_specialists_24_validation.joblib"),
    )
    parser.add_argument(
        "--model-out",
        type=Path,
        default=Path("./artifacts/hierarchical_specialists_24_full.joblib"),
    )
    parser.add_argument(
        "--submission-out",
        type=Path,
        default=Path("./output/hierarchical_specialists_24_submission.csv"),
    )
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--required-positive-folds", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--inference-batch-size", type=int, default=2048)
    parser.add_argument("--extract-batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=8e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--label-smoothing", type=float, default=0.02)
    parser.add_argument(
        "--class-weight",
        choices=("none", "balanced", "sqrt_balanced"),
        default="sqrt_balanced",
    )
    parser.add_argument("--distill-weight", type=float, default=0.08)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--calibration-rounds", type=int, default=1)
    parser.add_argument("--calibration-max-abs", type=float, default=0.15)
    parser.add_argument("--calibration-step", type=float, default=0.05)
    parser.add_argument("--min-oof-gain", type=float, default=0.003)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-epochs", type=int, default=3)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--allow-unapproved", action="store_true")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.hidden_dim % 4:
        raise ValueError("--hidden-dim must be divisible by 4")
    if args.folds < 2 or not 1 <= args.required_positive_folds <= args.folds:
        raise ValueError("Invalid fold stability settings")
    if set(SPECIALIZED_INDICES) & set(UNTOUCHED_INDICES):
        raise RuntimeError("Specialist and untouched actions overlap")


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
