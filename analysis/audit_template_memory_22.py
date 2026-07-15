"""Experiment 22 phase A: session-disjoint prompt-template memory audit.

The audit deliberately does not use validation labels from the same session as
the template bank.  It measures whether exact and abstract prompt templates
remain reliable on previously unseen sessions before a template expert is
allowed to touch the experiment-21 predictions.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import time
import unicodedata
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
from sklearn.model_selection import GroupKFold


ACTIONS = (
    "read_file",
    "grep_search",
    "list_directory",
    "glob_pattern",
    "edit_file",
    "write_file",
    "apply_patch",
    "run_bash",
    "run_tests",
    "lint_or_typecheck",
    "ask_user",
    "plan_task",
    "web_search",
    "respond_only",
)
ACTION_TO_INDEX = {action: index for index, action in enumerate(ACTIONS)}

CODE_BLOCK_RE = re.compile(r"```[\s\S]*?```", re.MULTILINE)
INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
QUOTED_RE = re.compile(r"(?P<quote>['\"])(?:\\.|(?!\1).){1,160}(?P=quote)")
URL_RE = re.compile(r"\b(?:https?://|www\.)\S+", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b")
UUID_RE = re.compile(
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}\b",
    re.IGNORECASE,
)
HASH_RE = re.compile(r"\b(?:0x)?[0-9a-f]{10,}\b", re.IGNORECASE)
PATH_RE = re.compile(
    r"(?:(?:[A-Za-z]:[\\/]|\.\.?[\\/]|/)[^\s'\"<>]+|(?:[\w.@+-]+[\\/]){1,}[\w.@+-]+)"
)
NUMBER_RE = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w.])")
SPACE_RE = re.compile(r"\s+")
TRAILING_PUNCT_RE = re.compile(r"[\s.!?~ㅋㅎㅠㅜ]+$")

LEVEL_NAMES = (
    "strict_prompt_actions2_status",
    "strict_prompt_last_status",
    "strict_prompt",
    "abstract_prompt_actions2_status",
    "abstract_prompt_last_status",
    "abstract_prompt",
    "abstract_edge_last_status",
)


def session_id(sample_id: str) -> str:
    return sample_id.rsplit("-step_", 1)[0]


def normalize_path(match: re.Match[str]) -> str:
    raw = match.group(0).replace("\\", "/").rstrip(".,;:!?)]}")
    suffix = PurePosixPath(raw).suffix.lower()
    if suffix and 1 < len(suffix) <= 10 and suffix[1:].isalnum():
        return f" <PATH{suffix}> "
    return " <PATH> "


def normalize_prompt(value: Any, *, abstract: bool) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    text = CODE_BLOCK_RE.sub(" <CODE> ", text)
    text = URL_RE.sub(" <URL> ", text)
    text = EMAIL_RE.sub(" <EMAIL> ", text)
    text = UUID_RE.sub(" <UUID> ", text)
    text = HASH_RE.sub(" <HASH> ", text)
    text = PATH_RE.sub(normalize_path, text)
    text = NUMBER_RE.sub(" <NUM> ", text)
    if abstract:
        text = INLINE_CODE_RE.sub(" <ARG> ", text)
        text = QUOTED_RE.sub(" <ARG> ", text)
    text = TRAILING_PUNCT_RE.sub("", text)
    return SPACE_RE.sub(" ", text).strip() or "<EMPTY>"


def result_status(value: Any) -> str:
    text = str(value or "").casefold()
    if any(token in text for token in ("error", "failed", "failure", "traceback")):
        return "failed"
    if any(token in text for token in ("success", "passed", "completed", "created", "updated")):
        return "passed"
    if not text.strip():
        return "empty"
    return "other"


def history_signature(sample: dict[str, Any]) -> tuple[str, str, str]:
    events = [
        event
        for event in sample.get("history", [])
        if isinstance(event, dict) and event.get("role") == "assistant_action"
    ]
    actions = [str(event.get("name") or "<unknown>") for event in events]
    last = actions[-1] if actions else "<none>"
    last_two = ">".join(actions[-2:]) if actions else "<none>"
    status = result_status(events[-1].get("result_summary")) if events else "none"
    return last, last_two, status


def template_keys(sample: dict[str, Any], edge_tokens: int) -> tuple[str, ...]:
    strict = normalize_prompt(sample.get("current_prompt"), abstract=False)
    abstract = normalize_prompt(sample.get("current_prompt"), abstract=True)
    tokens = abstract.split()
    if len(tokens) <= edge_tokens * 2:
        edge = abstract
    else:
        edge = " ".join(tokens[:edge_tokens] + ["<GAP>"] + tokens[-edge_tokens:])
    last, last_two, status = history_signature(sample)
    return (
        f"p={strict}|a2={last_two}|s={status}",
        f"p={strict}|a1={last}|s={status}",
        f"p={strict}",
        f"p={abstract}|a2={last_two}|s={status}",
        f"p={abstract}|a1={last}|s={status}",
        f"p={abstract}",
        f"e={edge}|a1={last}|s={status}",
    )


def load_rows(data_dir: Path, limit: int | None) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray]:
    with (data_dir / "train_labels.csv").open(newline="", encoding="utf-8-sig") as file:
        label_map = {row["id"]: ACTION_TO_INDEX[row["action"]] for row in csv.DictReader(file)}
    samples: list[dict[str, Any]] = []
    labels: list[int] = []
    groups: list[str] = []
    with (data_dir / "train.jsonl").open(encoding="utf-8") as file:
        for line in file:
            sample = json.loads(line)
            sample_id = str(sample["id"])
            samples.append(sample)
            labels.append(label_map[sample_id])
            groups.append(session_id(sample_id))
            if limit is not None and len(samples) >= limit:
                break
    return samples, np.asarray(labels, dtype=np.int16), np.asarray(groups)


def wilson_lower(successes: int, total: int, z: float = 1.96) -> float:
    if total <= 0:
        return 0.0
    probability = successes / total
    denominator = 1.0 + z * z / total
    centre = probability + z * z / (2.0 * total)
    margin = z * math.sqrt(probability * (1.0 - probability) / total + z * z / (4.0 * total * total))
    return (centre - margin) / denominator


def build_tables(
    keys: list[tuple[str, ...]], labels: np.ndarray, rows: np.ndarray
) -> list[dict[str, np.ndarray]]:
    tables: list[dict[str, np.ndarray]] = [dict() for _ in LEVEL_NAMES]
    for row in rows:
        for level, key in enumerate(keys[int(row)]):
            counts = tables[level].get(key)
            if counts is None:
                counts = np.zeros(len(ACTIONS), dtype=np.uint16)
                tables[level][key] = counts
            counts[int(labels[row])] += 1
    return tables


def fill_candidates(
    keys: list[tuple[str, ...]],
    rows: np.ndarray,
    tables: list[dict[str, np.ndarray]],
    predictions: np.ndarray,
    supports: np.ndarray,
    purities: np.ndarray,
    lower_bounds: np.ndarray,
) -> None:
    for row in rows:
        for level, key in enumerate(keys[int(row)]):
            counts = tables[level].get(key)
            if counts is None:
                continue
            total = int(counts.sum())
            prediction = int(counts.argmax())
            top = int(counts[prediction])
            predictions[row, level] = prediction
            supports[row, level] = total
            purities[row, level] = top / total
            lower_bounds[row, level] = wilson_lower(top, total)


def choose_candidates(
    predictions: np.ndarray,
    supports: np.ndarray,
    purities: np.ndarray,
    lower_bounds: np.ndarray,
    min_support: int,
    min_purity: float,
    min_lower: float,
    excluded_indices: tuple[int, ...] = (),
) -> tuple[np.ndarray, np.ndarray]:
    eligible = (
        (predictions >= 0)
        & (supports >= min_support)
        & (purities >= min_purity)
        & (lower_bounds >= min_lower)
    )
    if excluded_indices:
        eligible &= ~np.isin(predictions, np.asarray(excluded_indices, dtype=np.int16))
    reliability = np.where(eligible, lower_bounds + np.log1p(supports) * 1e-5, -1.0)
    levels = reliability.argmax(axis=1)
    rows = np.arange(len(predictions))
    selected = reliability[rows, levels] >= 0.0
    output = np.full(len(predictions), -1, dtype=np.int16)
    output[selected] = predictions[rows[selected], levels[selected]]
    return output, levels.astype(np.int8)


def evaluate_selection(
    labels: np.ndarray,
    fold_ids: np.ndarray,
    selected: np.ndarray,
    levels: np.ndarray,
) -> dict[str, Any]:
    mask = selected >= 0
    count = int(mask.sum())
    correct = selected == labels
    per_class = {}
    for index, action in enumerate(ACTIONS):
        class_mask = mask & (selected == index)
        cases = int(class_mask.sum())
        if cases:
            per_class[action] = {
                "cases": cases,
                "precision": float((labels[class_mask] == index).mean()),
            }
    fold_rows = []
    for fold in sorted(set(int(value) for value in fold_ids)):
        fold_mask = mask & (fold_ids == fold)
        fold_count = int(fold_mask.sum())
        fold_rows.append(
            {
                "fold": fold,
                "cases": fold_count,
                "coverage": fold_count / int((fold_ids == fold).sum()),
                "precision": float(correct[fold_mask].mean()) if fold_count else 0.0,
            }
        )
    level_counts = Counter(LEVEL_NAMES[int(level)] for level in levels[mask])
    return {
        "cases": count,
        "coverage": count / len(labels),
        "precision": float(correct[mask].mean()) if count else 0.0,
        "folds": fold_rows,
        "level_counts": dict(level_counts),
        "per_class": per_class,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("./data"))
    parser.add_argument("--output", type=Path, default=Path("./analysis/template_memory_22_audit.json"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--edge-tokens", type=int, default=12)
    parser.add_argument(
        "--excluded-actions",
        default="edit_file,write_file,respond_only",
        help="Template targets that are already protected by experiment 21.",
    )
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    started = time.monotonic()
    samples, labels, groups = load_rows(args.data_dir, args.limit)
    excluded_actions = tuple(
        value.strip() for value in args.excluded_actions.split(",") if value.strip()
    )
    unknown = sorted(set(excluded_actions) - set(ACTIONS))
    if unknown:
        raise ValueError(f"Unknown excluded actions: {unknown}")
    excluded_indices = tuple(ACTION_TO_INDEX[action] for action in excluded_actions)
    print(f"loaded rows={len(samples):,} sessions={len(set(groups)):,}")
    keys = [template_keys(sample, args.edge_tokens) for sample in samples]
    predictions = np.full((len(samples), len(LEVEL_NAMES)), -1, dtype=np.int16)
    supports = np.zeros_like(predictions, dtype=np.int32)
    purities = np.zeros_like(predictions, dtype=np.float32)
    lower_bounds = np.zeros_like(predictions, dtype=np.float32)
    fold_ids = np.full(len(samples), -1, dtype=np.int8)
    splitter = GroupKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    for fold, (train_rows, valid_rows) in enumerate(splitter.split(labels, labels, groups=groups)):
        train_sessions = set(groups[train_rows])
        if train_sessions.intersection(groups[valid_rows]):
            raise RuntimeError("Session leakage in audit split")
        tables = build_tables(keys, labels, train_rows)
        fill_candidates(keys, valid_rows, tables, predictions, supports, purities, lower_bounds)
        fold_ids[valid_rows] = fold
        print(
            f"fold={fold+1}/{args.folds} train={len(train_rows):,} valid={len(valid_rows):,} "
            f"keys={sum(len(table) for table in tables):,}"
        )

    grids = []
    for min_support in (2, 3, 4, 5, 8, 12, 20):
        for min_purity in (0.70, 0.80, 0.90, 0.95, 1.00):
            for min_lower in (0.0, 0.50, 0.60, 0.70, 0.80):
                selected, levels = choose_candidates(
                    predictions,
                    supports,
                    purities,
                    lower_bounds,
                    min_support,
                    min_purity,
                    min_lower,
                    excluded_indices,
                )
                result = evaluate_selection(labels, fold_ids, selected, levels)
                result["config"] = {
                    "min_support": min_support,
                    "min_purity": min_purity,
                    "min_wilson_lower": min_lower,
                }
                grids.append(result)
    grids.sort(key=lambda row: (row["precision"], row["coverage"]), reverse=True)

    candidates = [
        row
        for row in grids
        if row["coverage"] >= 0.002
        and row["precision"] >= 0.85
        and min(fold["precision"] for fold in row["folds"] if fold["cases"]) >= 0.80
    ]
    candidates.sort(key=lambda row: (row["coverage"], row["precision"]), reverse=True)
    recommended = candidates[0] if candidates else None
    decision = "continue_to_model22" if recommended else "stop_template_memory"
    frontier = {}
    for minimum_coverage in (0.0001, 0.001, 0.002, 0.005, 0.01, 0.02):
        feasible = [row for row in grids if row["coverage"] >= minimum_coverage]
        frontier[str(minimum_coverage)] = (
            max(feasible, key=lambda row: (row["precision"], row["coverage"]))
            if feasible
            else None
        )
    report = {
        "schema_version": 1,
        "experiment": "22_session_oof_template_memory_audit",
        "rows": len(samples),
        "sessions": len(set(groups)),
        "folds": args.folds,
        "level_names": LEVEL_NAMES,
        "excluded_actions": excluded_actions,
        "decision": decision,
        "acceptance": {
            "min_coverage": 0.002,
            "min_precision": 0.85,
            "min_fold_precision": 0.80,
        },
        "recommended": recommended,
        "precision_coverage_frontier": frontier,
        "top_precision": grids[:10],
        "top_coverage_at_85_precision": candidates[:10],
        "elapsed_sec": time.monotonic() - started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if recommended:
        print(
            f"decision={decision} coverage={recommended['coverage']:.4f} "
            f"precision={recommended['precision']:.4f} config={recommended['config']}"
        )
    else:
        print(f"decision={decision} no configuration passed the acceptance gate")
    print(f"report_saved={args.output} elapsed_sec={report['elapsed_sec']:.1f}")


if __name__ == "__main__":
    main()
