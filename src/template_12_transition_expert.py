"""Experiment 12: normalized prompt-template and action-transition expert.

This is a conservative specialist layered on top of experiment 11.  It does
not train a Transformer.  Exact/backoff template statistics are fitted on a
session-disjoint split and may override model 11 only when support, purity and
base-model confidence satisfy a validated gate.
"""

from __future__ import annotations

import argparse
import json
import re
import time
import unicodedata
from collections import defaultdict
from pathlib import Path, PurePosixPath
from typing import Any

import joblib
import numpy as np
import torch
from safetensors.torch import load_file
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import GroupShuffleSplit

from lr_05_context_tfidf import predict_proba_samples as lr_predict_proba
from mdeberta_06_multimodal import ACTIONS, ACTION_TO_LABEL, load_jsonl, load_labels
from mdeberta_11_cached_reuse import ids_digest, load_head
from rf_04_context_meta import result_status, safe_list, session_id


CODE_BLOCK_RE = re.compile(r"```[\s\S]*?```", re.MULTILINE)
URL_RE = re.compile(r"\b(?:https?://|www\.)\S+", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b")
UUID_RE = re.compile(
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}\b",
    re.IGNORECASE,
)
HEX_RE = re.compile(r"\b(?:0x)?[0-9a-f]{12,}\b", re.IGNORECASE)
PATH_RE = re.compile(
    r"(?:(?:[A-Za-z]:[\\/]|\.\.?[\\/]|/)[^\s'\"<>]+|(?:[\w.@+-]+[\\/]){1,}[\w.@+-]+)"
)
NUMBER_RE = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w.])")
SPACE_RE = re.compile(r"\s+")

LEVEL_NAMES = (
    "prompt_actions3_status",
    "prompt_last_status",
    "prompt_only",
    "prefix_last_status",
    "prefix_only",
)


def normalize_path(match: re.Match[str]) -> str:
    raw = match.group(0).replace("\\", "/").rstrip(".,;:!?)]}")
    suffix = PurePosixPath(raw).suffix.lower()
    if suffix and 1 < len(suffix) <= 10 and suffix[1:].isalnum():
        return f" <PATH{suffix}> "
    return " <PATH> "


def normalize_prompt(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    text = CODE_BLOCK_RE.sub(" <CODE> ", text)
    text = URL_RE.sub(" <URL> ", text)
    text = EMAIL_RE.sub(" <EMAIL> ", text)
    text = UUID_RE.sub(" <UUID> ", text)
    text = HEX_RE.sub(" <HEX> ", text)
    text = PATH_RE.sub(normalize_path, text)
    text = NUMBER_RE.sub(" <NUM> ", text)
    return SPACE_RE.sub(" ", text).strip() or "<EMPTY>"


def action_history(sample: dict[str, Any]) -> tuple[list[str], str]:
    events = [event for event in safe_list(sample.get("history")) if isinstance(event, dict)]
    action_events = [event for event in events if event.get("role") == "assistant_action"]
    actions = [str(event.get("name", "unknown")) for event in action_events]
    result = str(action_events[-1].get("result_summary", "")) if action_events else ""
    return actions, result_status(result)


def template_keys(sample: dict[str, Any], prefix_tokens: int = 14) -> tuple[str, ...]:
    prompt = normalize_prompt(sample.get("current_prompt", ""))
    prefix = " ".join(prompt.split()[:prefix_tokens])
    actions, status = action_history(sample)
    last = actions[-1] if actions else "<none>"
    last_three = ">".join(actions[-3:]) if actions else "<none>"
    return (
        f"p={prompt}|a3={last_three}|s={status}",
        f"p={prompt}|a1={last}|s={status}",
        f"p={prompt}",
        f"x={prefix}|a1={last}|s={status}",
        f"x={prefix}",
    )


def fit_template_tables(
    samples: list[dict[str, Any]], labels: np.ndarray, prefix_tokens: int
) -> list[dict[str, np.ndarray]]:
    tables: list[dict[str, np.ndarray]] = [dict() for _ in LEVEL_NAMES]
    for sample, label in zip(samples, labels, strict=True):
        for level, key in enumerate(template_keys(sample, prefix_tokens)):
            counts = tables[level].get(key)
            if counts is None:
                counts = np.zeros(len(ACTIONS), dtype=np.uint32)
                tables[level][key] = counts
            counts[int(label)] += 1
    print(
        "template_keys="
        + json.dumps(
            {name: len(table) for name, table in zip(LEVEL_NAMES, tables, strict=True)}
        )
    )
    return tables


def template_candidates(
    samples: list[dict[str, Any]],
    tables: list[dict[str, np.ndarray]],
    prefix_tokens: int,
) -> dict[str, np.ndarray]:
    rows = len(samples)
    levels = len(tables)
    predictions = np.full((rows, levels), -1, dtype=np.int16)
    support = np.zeros((rows, levels), dtype=np.int32)
    purity = np.zeros((rows, levels), dtype=np.float32)
    for row, sample in enumerate(samples):
        for level, key in enumerate(template_keys(sample, prefix_tokens)):
            counts = tables[level].get(key)
            if counts is None:
                continue
            total = int(counts.sum())
            prediction = int(counts.argmax())
            predictions[row, level] = prediction
            support[row, level] = total
            purity[row, level] = float(counts[prediction] / total)
    return {"predictions": predictions, "support": support, "purity": purity}


def choose_template(
    candidates: dict[str, np.ndarray], min_support: int, min_purity: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rows, levels = candidates["predictions"].shape
    chosen_prediction = np.full(rows, -1, dtype=np.int16)
    chosen_support = np.zeros(rows, dtype=np.int32)
    chosen_purity = np.zeros(rows, dtype=np.float32)
    chosen_level = np.full(rows, -1, dtype=np.int8)
    for level in range(levels):
        mask = (
            (chosen_prediction < 0)
            & (candidates["predictions"][:, level] >= 0)
            & (candidates["support"][:, level] >= min_support)
            & (candidates["purity"][:, level] >= min_purity)
        )
        chosen_prediction[mask] = candidates["predictions"][mask, level]
        chosen_support[mask] = candidates["support"][mask, level]
        chosen_purity[mask] = candidates["purity"][mask, level]
        chosen_level[mask] = level
    return chosen_prediction, chosen_support, chosen_purity, chosen_level


def fixed_macro_f1(labels: np.ndarray, predictions: np.ndarray) -> float:
    return float(
        f1_score(
            labels,
            predictions,
            labels=np.arange(len(ACTIONS)),
            average="macro",
            zero_division=0,
        )
    )


def gate_predictions(
    base_probabilities: np.ndarray,
    candidates: dict[str, np.ndarray],
    config: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    base_prediction = base_probabilities.argmax(axis=1)
    selected, support, purity, level = choose_template(
        candidates, int(config["min_support"]), float(config["min_purity"])
    )
    safe_selected = np.maximum(selected, 0)
    row_index = np.arange(len(base_prediction))
    base_confidence = base_probabilities[row_index, base_prediction]
    expert_base_probability = base_probabilities[row_index, safe_selected]
    advantage = purity - expert_base_probability
    enabled = np.zeros(len(ACTIONS), dtype=bool)
    enabled[np.asarray(config.get("enabled_classes", []), dtype=np.int64)] = True
    override = (
        (selected >= 0)
        & (selected != base_prediction)
        & enabled[safe_selected]
        & (base_confidence <= float(config["max_base_confidence"]))
        & (advantage >= float(config["min_advantage"]))
    )
    predictions = base_prediction.copy()
    predictions[override] = selected[override]
    details = {
        "selected": selected,
        "support": support,
        "purity": purity,
        "level": level,
        "base_prediction": base_prediction,
        "base_confidence": base_confidence,
        "advantage": advantage,
    }
    return predictions, override, details


def disabled_gate() -> dict[str, Any]:
    return {
        "min_support": 10**9,
        "min_purity": 1.1,
        "max_base_confidence": 0.0,
        "min_advantage": 1.1,
        "enabled_classes": [],
    }


def optimize_gate(
    labels: np.ndarray,
    base_probabilities: np.ndarray,
    candidates: dict[str, np.ndarray],
    supports: tuple[int, ...],
    purities: tuple[float, ...],
    base_confidences: tuple[float, ...],
    advantages: tuple[float, ...],
) -> tuple[dict[str, Any], float, int]:
    base_prediction = base_probabilities.argmax(axis=1)
    best_score = fixed_macro_f1(labels, base_prediction)
    best_config = disabled_gate()
    best_overrides = 0
    all_classes = list(range(len(ACTIONS)))
    for min_support in supports:
        for min_purity in purities:
            selected, _, purity, _ = choose_template(candidates, min_support, min_purity)
            safe_selected = np.maximum(selected, 0)
            rows = np.arange(len(labels))
            base_confidence = base_probabilities[rows, base_prediction]
            advantage = purity - base_probabilities[rows, safe_selected]
            disagreement = (selected >= 0) & (selected != base_prediction)
            for max_base_confidence in base_confidences:
                confidence_mask = disagreement & (base_confidence <= max_base_confidence)
                for min_advantage in advantages:
                    override = confidence_mask & (advantage >= min_advantage)
                    predictions = base_prediction.copy()
                    predictions[override] = selected[override]
                    score = fixed_macro_f1(labels, predictions)
                    if score > best_score + 1e-10:
                        best_score = score
                        best_overrides = int(override.sum())
                        best_config = {
                            "min_support": int(min_support),
                            "min_purity": float(min_purity),
                            "max_base_confidence": float(max_base_confidence),
                            "min_advantage": float(min_advantage),
                            "enabled_classes": all_classes,
                        }

    if not best_config["enabled_classes"]:
        return best_config, best_score, best_overrides
    improved = True
    while improved:
        improved = False
        for class_index in tuple(best_config["enabled_classes"]):
            trial = dict(best_config)
            trial["enabled_classes"] = [
                value for value in best_config["enabled_classes"] if value != class_index
            ]
            predictions, override, _ = gate_predictions(base_probabilities, candidates, trial)
            score = fixed_macro_f1(labels, predictions)
            if score > best_score + 1e-10:
                best_config = trial
                best_score = score
                best_overrides = int(override.sum())
                improved = True
    return best_config, best_score, best_overrides


def conservative_gate(
    labels: np.ndarray,
    base_probabilities: np.ndarray,
    candidates: dict[str, np.ndarray],
    min_support: int,
    min_purity: float,
    max_base_confidence: float,
    min_advantage: float,
    min_class_cases: int,
    min_class_precision: float,
) -> tuple[dict[str, Any], float, int]:
    initial = {
        "min_support": min_support,
        "min_purity": min_purity,
        "max_base_confidence": max_base_confidence,
        "min_advantage": min_advantage,
        "enabled_classes": list(range(len(ACTIONS))),
    }
    _, initial_override, details = gate_predictions(base_probabilities, candidates, initial)
    enabled: list[int] = []
    for class_index in range(len(ACTIONS)):
        mask = initial_override & (details["selected"] == class_index)
        if int(mask.sum()) < min_class_cases:
            continue
        expert_accuracy = float((labels[mask] == class_index).mean())
        base_accuracy = float((labels[mask] == details["base_prediction"][mask]).mean())
        if expert_accuracy >= min_class_precision and expert_accuracy > base_accuracy:
            enabled.append(class_index)
    initial["enabled_classes"] = enabled
    predictions, override, _ = gate_predictions(base_probabilities, candidates, initial)
    return initial, fixed_macro_f1(labels, predictions), int(override.sum())


@torch.no_grad()
def cached_transformer_probabilities(
    cache_path: Path,
    head_dir: Path,
    batch_size: int,
    correction_override: float | None,
    row_limit: int,
) -> np.ndarray:
    cached = load_file(cache_path, device="cpu")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    head, config = load_head(head_dir, device)
    correction = (
        float(config.get("correction_weight", 1.0))
        if correction_override is None
        else correction_override
    )
    bias = torch.tensor(config.get("class_bias", [0.0] * len(ACTIONS)), device=device)
    rows: list[np.ndarray] = []
    fusion = cached["fusion"]
    base_logits = cached["base_logits"]
    if len(fusion) < row_limit:
        raise ValueError(
            f"Fusion cache has {len(fusion):,} rows but {row_limit:,} are required"
        )
    fusion = fusion[:row_limit]
    base_logits = base_logits[:row_limit]
    for start in range(0, row_limit, batch_size):
        stop = min(row_limit, start + batch_size)
        fusion_batch = fusion[start:stop].to(device=device, dtype=torch.float32)
        base_batch = base_logits[start:stop].to(device=device, dtype=torch.float32)
        output = head(fusion_batch, base_batch)
        corrected = base_batch + correction * (output["logits"] - base_batch)
        rows.append(torch.softmax(corrected + bias, dim=-1).cpu().numpy())
    return np.concatenate(rows)


def batched_lr_probabilities(
    samples: list[dict[str, Any]], lr_artifact: dict[str, Any], batch_size: int
) -> np.ndarray:
    rows = [
        lr_predict_proba(samples[start : start + batch_size], lr_artifact)
        for start in range(0, len(samples), batch_size)
    ]
    return np.concatenate(rows)


def base_probabilities_from_artifacts(
    samples: list[dict[str, Any]], args: argparse.Namespace
) -> np.ndarray:
    metadata_path = args.cache_path.with_suffix(".json")
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if int(metadata.get("rows", -1)) == len(samples):
            if metadata.get("ids_sha256") != ids_digest(samples):
                raise ValueError("Fusion cache row order does not match train.jsonl")
        elif int(metadata.get("rows", -1)) < len(samples):
            raise ValueError("Fusion cache contains fewer rows than train.jsonl")
    print("computing_cached_model11_probabilities")
    transformer = cached_transformer_probabilities(
        args.cache_path,
        args.head_dir,
        args.head_batch_size,
        args.correction_weight,
        len(samples),
    )
    if args.transformer_weight >= 1.0:
        return transformer
    print("computing_lr05_probabilities")
    lr_artifact = joblib.load(args.lr_model_path)
    lr_probabilities = batched_lr_probabilities(samples, lr_artifact, args.lr_batch_size)
    probabilities = (
        args.transformer_weight * transformer
        + (1.0 - args.transformer_weight) * lr_probabilities
    )
    return probabilities / probabilities.sum(axis=1, keepdims=True)


def parse_numbers(value: str, converter: Any) -> tuple[Any, ...]:
    return tuple(converter(part.strip()) for part in value.split(",") if part.strip())


def print_gate_report(
    name: str,
    labels: np.ndarray,
    base_probabilities: np.ndarray,
    candidates: dict[str, np.ndarray],
    config: dict[str, Any],
) -> None:
    predictions, override, details = gate_predictions(base_probabilities, candidates, config)
    correct_overrides = int((predictions[override] == labels[override]).sum())
    base_correct = int((details["base_prediction"][override] == labels[override]).sum())
    print(
        f"gate={name} macro_f1={fixed_macro_f1(labels, predictions):.6f} "
        f"accuracy={accuracy_score(labels, predictions):.6f} overrides={int(override.sum())} "
        f"expert_correct={correct_overrides} replaced_base_correct={base_correct}"
    )
    print(f"gate_{name}_config={json.dumps(config, ensure_ascii=False)}")


def train_full(args: argparse.Namespace) -> None:
    started = time.monotonic()
    samples = load_jsonl(args.data_dir / "train.jsonl", limit=args.limit)
    label_map = load_labels(args.data_dir / "train_labels.csv")
    ids = [str(sample.get("id", "")) for sample in samples]
    labels = np.asarray([ACTION_TO_LABEL[label_map[sample_id]] for sample_id in ids])
    groups = np.asarray([session_id(sample_id) for sample_id in ids])
    base_probabilities = base_probabilities_from_artifacts(samples, args)
    if len(base_probabilities) != len(samples):
        raise ValueError("Experiment-11 cache row count does not match train.jsonl")
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=args.valid_size, random_state=args.random_state
    )
    train_index, valid_index = next(splitter.split(samples, labels, groups=groups))
    train_samples = [samples[index] for index in train_index]
    valid_samples = [samples[index] for index in valid_index]
    validation_tables = fit_template_tables(
        train_samples, labels[train_index], args.prefix_tokens
    )
    candidates = template_candidates(valid_samples, validation_tables, args.prefix_tokens)
    validation_base = base_probabilities[valid_index]
    base_prediction = validation_base.argmax(axis=1)
    base_score = fixed_macro_f1(labels[valid_index], base_prediction)
    print(
        f"validation_rows={len(valid_index):,} base_macro_f1={base_score:.6f} "
        f"base_accuracy={accuracy_score(labels[valid_index], base_prediction):.6f}"
    )
    validation_gate, validation_score, validation_overrides = optimize_gate(
        labels[valid_index],
        validation_base,
        candidates,
        parse_numbers(args.support_grid, int),
        parse_numbers(args.purity_grid, float),
        parse_numbers(args.base_confidence_grid, float),
        parse_numbers(args.advantage_grid, float),
    )
    conservative, conservative_score, conservative_overrides = conservative_gate(
        labels[valid_index],
        validation_base,
        candidates,
        args.conservative_support,
        args.conservative_purity,
        args.conservative_base_confidence,
        args.conservative_advantage,
        args.conservative_min_class_cases,
        args.conservative_min_class_precision,
    )
    print_gate_report(
        "validation", labels[valid_index], validation_base, candidates, validation_gate
    )
    print_gate_report(
        "conservative", labels[valid_index], validation_base, candidates, conservative
    )
    validation_predictions, _, _ = gate_predictions(
        validation_base, candidates, validation_gate
    )
    print(
        classification_report(
            labels[valid_index],
            validation_predictions,
            labels=np.arange(len(ACTIONS)),
            target_names=list(ACTIONS),
            digits=4,
            zero_division=0,
        )
    )

    final_tables = fit_template_tables(samples, labels, args.prefix_tokens)
    artifact = {
        "schema_version": 1,
        "experiment": "12_normalized_template_transition_expert",
        "actions": ACTIONS,
        "level_names": LEVEL_NAMES,
        "prefix_tokens": args.prefix_tokens,
        "tables": final_tables,
        "gates": {
            "validation": validation_gate,
            "conservative": conservative,
            "off": disabled_gate(),
        },
        "validation": {
            "base_macro_f1": base_score,
            "validation_macro_f1": validation_score,
            "validation_overrides": validation_overrides,
            "conservative_macro_f1": conservative_score,
            "conservative_overrides": conservative_overrides,
        },
    }
    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, args.model_out, compress=3)
    elapsed = (time.monotonic() - started) / 60
    print(
        f"template_artifact_saved={args.model_out} "
        f"size_mb={args.model_out.stat().st_size/(1024*1024):.1f} elapsed_min={elapsed:.1f}"
    )


def predict_with_gate(
    samples: list[dict[str, Any]],
    artifact: dict[str, Any],
    base_probabilities: np.ndarray,
    gate_mode: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    if gate_mode not in artifact["gates"]:
        raise ValueError(f"Unknown gate mode: {gate_mode}")
    candidates = template_candidates(
        samples, artifact["tables"], int(artifact["prefix_tokens"])
    )
    predictions, override, details = gate_predictions(
        base_probabilities, candidates, artifact["gates"][gate_mode]
    )
    stats = {
        "overrides": int(override.sum()),
        "coverage": float((details["selected"] >= 0).mean()),
        "level_counts": {
            LEVEL_NAMES[level]: int((details["level"][override] == level).sum())
            for level in range(len(LEVEL_NAMES))
        },
    }
    return predictions, stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("./data"))
    parser.add_argument("--cache-path", type=Path, required=True)
    parser.add_argument("--head-dir", type=Path, required=True)
    parser.add_argument("--lr-model-path", type=Path, required=True)
    parser.add_argument("--model-out", type=Path, required=True)
    parser.add_argument("--transformer-weight", type=float, default=0.9)
    parser.add_argument("--correction-weight", type=float, default=None)
    parser.add_argument("--head-batch-size", type=int, default=4096)
    parser.add_argument("--lr-batch-size", type=int, default=5000)
    parser.add_argument("--prefix-tokens", type=int, default=14)
    parser.add_argument("--valid-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--support-grid", default="2,3,4,5,8,12,20")
    parser.add_argument("--purity-grid", default="0.60,0.70,0.80,0.85,0.90,0.95,1.0")
    parser.add_argument("--base-confidence-grid", default="0.45,0.55,0.65,0.75,0.85,0.95")
    parser.add_argument("--advantage-grid", default="-0.05,0.0,0.05,0.10,0.15")
    parser.add_argument("--conservative-support", type=int, default=5)
    parser.add_argument("--conservative-purity", type=float, default=0.90)
    parser.add_argument("--conservative-base-confidence", type=float, default=0.85)
    parser.add_argument("--conservative-advantage", type=float, default=0.05)
    parser.add_argument("--conservative-min-class-cases", type=int, default=5)
    parser.add_argument("--conservative-min-class-precision", type=float, default=0.85)
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0.0 <= args.transformer_weight <= 1.0:
        raise ValueError("--transformer-weight must be between 0 and 1")
    train_full(args)


if __name__ == "__main__":
    main()
