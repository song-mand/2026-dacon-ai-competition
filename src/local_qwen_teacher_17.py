"""Experiment 17: offline Qwen3-8B-AWQ teacher evaluation.

The 6.1 GB teacher is a development-only model and is never packaged in the
competition submission.  The pilot uses the exact session-group validation
split from experiments 14 and 15 and is fully resumable.

Workflow: prepare -> smoke -> run -> score
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit

from api_teacher_16 import (
    ACTIONS,
    ACTION_TO_INDEX,
    load_jsonl,
    load_labels,
    serialize_context,
    session_id,
    sha256_file,
    write_json,
    write_jsonl,
)


MODEL_REPO = "Qwen/Qwen3-8B-AWQ"
PROMPT_VERSION = "local-qwen17-choice-v1"
SCHEMA_VERSION = 1
BASELINE_VALIDATION_MACRO_F1 = 0.709686

SYSTEM_PROMPT = """You classify the immediate next action of a coding agent.
Return exactly one label and nothing else. Predict the next operation, not a
later outcome.

Labels:
- read_file: read the contents of a known file
- grep_search: search inside files for a content pattern
- list_directory: list the direct contents of a known directory
- glob_pattern: locate paths using filename or wildcard patterns
- edit_file: directly modify an existing file
- write_file: create a new file or replace a whole file
- apply_patch: apply a structured diff to existing files
- run_bash: execute a general shell command
- run_tests: execute tests
- lint_or_typecheck: execute lint, formatting checks, or type checking
- ask_user: ask for missing information that blocks progress
- plan_task: formulate or update a multi-step plan
- web_search: retrieve current or external information from the internet
- respond_only: answer without a tool

Close-label rules: unknown path lookup is glob_pattern; known directory
inspection is list_directory; content lookup is grep_search; known file
inspection is read_file. Tests are run_tests, static checks are
lint_or_typecheck, and other commands are run_bash. Use ask_user only for a
real blocker. Output exactly one of the 14 labels."""

ACTION_PATTERN = re.compile(
    r"(?<![a-z0-9_])(" + "|".join(map(re.escape, ACTIONS)) + r")(?![a-z0-9_])",
    flags=re.IGNORECASE,
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def append_ledger(project_dir: Path, event: str, details: dict[str, Any]) -> None:
    ledger = project_dir / "analysis" / "qwen_teacher_17" / "RUN_LEDGER.md"
    ledger.parent.mkdir(parents=True, exist_ok=True)
    if not ledger.exists():
        ledger.write_text(
            "# Qwen Teacher Experiment 17 Run Ledger\n\n"
            "The teacher is local and no API calls are made. Times are UTC.\n\n",
            encoding="utf-8",
        )
    with ledger.open("a", encoding="utf-8") as file:
        file.write(f"## {utc_now()} - {event}\n\n")
        file.write("    " + json.dumps(details, ensure_ascii=False, sort_keys=True))
        file.write("\n\n")


def file_inventory(base_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(base_dir.glob("*")):
        if path.is_file():
            rows.append({"name": path.name, "bytes": path.stat().st_size})
    return rows


def checkpoint_fingerprint(base_dir: Path) -> str:
    inventory = file_inventory(base_dir)
    config_path = base_dir / "config.json"
    payload = {
        "inventory": inventory,
        "config_sha256": sha256_file(config_path) if config_path.is_file() else None,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()


def build_messages(context: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": context + "\n\nNEXT_ACTION_LABEL=",
        },
    ]


def render_prompt(tokenizer: Any, context: str) -> str:
    messages = build_messages(context)
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def parse_action(text: str) -> str | None:
    candidate = text.strip().lower()
    if "</think>" in candidate:
        candidate = candidate.rsplit("</think>", maxsplit=1)[-1].strip()
    candidate = candidate.strip("`'\" \t\r\n.:,;[]{}()")
    if candidate in ACTION_TO_INDEX:
        return candidate
    try:
        decoded = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        decoded = None
    if isinstance(decoded, dict) and decoded.get("action") in ACTION_TO_INDEX:
        return str(decoded["action"])
    matches = ACTION_PATTERN.findall(candidate)
    unique = list(dict.fromkeys(match.lower() for match in matches))
    return unique[0] if len(unique) == 1 else None


def append_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
            file.write("\n")
        file.flush()


def prepare(args: argparse.Namespace) -> None:
    selection_path = args.run_dir / "selection.jsonl"
    manifest_path = args.run_dir / "manifest.json"
    result_paths = (
        args.run_dir / "smoke_predictions.jsonl",
        args.run_dir / "predictions.jsonl",
        args.run_dir / "metrics.json",
    )
    if any(path.exists() for path in result_paths):
        raise FileExistsError(
            "This run already contains teacher results. Use a new RUN_NAME_17."
        )
    if (selection_path.exists() or manifest_path.exists()) and not args.force:
        raise FileExistsError(
            f"Pilot already exists in {args.run_dir}. Use --force intentionally."
        )

    samples = load_jsonl(args.data_dir / "train.jsonl")
    label_map = load_labels(args.data_dir / "train_labels.csv")
    sample_ids = [str(sample.get("id", "")) for sample in samples]
    labels = np.asarray(
        [ACTION_TO_INDEX[label_map[sample_id]] for sample_id in sample_ids],
        dtype=np.int64,
    )
    groups = np.asarray([session_id(sample_id) for sample_id in sample_ids])
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=args.valid_size, random_state=args.seed
    )
    train_indices, valid_indices = next(
        splitter.split(labels, labels, groups=groups)
    )
    if set(groups[train_indices]) & set(groups[valid_indices]):
        raise RuntimeError("Session leakage detected")

    rng = np.random.default_rng(args.seed)
    selected_indices: list[int] = []
    full_counts: dict[str, int] = {}
    selected_counts: dict[str, int] = {}
    for action_index, action in enumerate(ACTIONS):
        candidates = valid_indices[labels[valid_indices] == action_index].copy()
        rng.shuffle(candidates)
        selected = candidates[: min(args.per_class, len(candidates))]
        if len(selected) == 0:
            raise RuntimeError(f"No validation rows for {action}")
        selected_indices.extend(int(index) for index in selected)
        full_counts[action] = int(len(candidates))
        selected_counts[action] = int(len(selected))
    rng.shuffle(selected_indices)

    selection_rows: list[dict[str, Any]] = []
    for ordinal, index in enumerate(selected_indices, start=1):
        sample_id = sample_ids[index]
        true_action = ACTIONS[int(labels[index])]
        context = serialize_context(samples[index], args.recent_events)
        selection_rows.append(
            {
                "custom_id": f"qwen17-{ordinal:06d}",
                "id": sample_id,
                "true_action": true_action,
                "session_id": session_id(sample_id),
                "importance_weight": full_counts[true_action]
                / selected_counts[true_action],
                "context": context,
                "context_sha256": hashlib.sha256(
                    context.encode("utf-8")
                ).hexdigest(),
            }
        )

    args.run_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(selection_path, selection_rows)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "prompt_version": PROMPT_VERSION,
        "created_at_utc": utc_now(),
        "model_repo": MODEL_REPO,
        "base_dir": str(args.base_dir),
        "checkpoint_fingerprint": (
            checkpoint_fingerprint(args.base_dir) if args.base_dir.is_dir() else None
        ),
        "seed": args.seed,
        "valid_size": args.valid_size,
        "recent_events": args.recent_events,
        "per_class": args.per_class,
        "smoke_count": args.smoke_count,
        "train_rows": len(samples),
        "train_split_rows": int(len(train_indices)),
        "validation_split_rows": int(len(valid_indices)),
        "request_count": len(selection_rows),
        "full_validation_class_counts": full_counts,
        "selected_class_counts": selected_counts,
        "train_jsonl_sha256": sha256_file(args.data_dir / "train.jsonl"),
        "train_labels_sha256": sha256_file(args.data_dir / "train_labels.csv"),
        "selection_sha256": sha256_file(selection_path),
        "api_calls": False,
        "submission_packaged": False,
        "license": "Apache-2.0",
    }
    write_json(manifest_path, manifest)
    append_ledger(
        args.project_dir,
        "prepare",
        {
            "run_dir": str(args.run_dir),
            "rows": len(selection_rows),
            "selection_sha256": manifest["selection_sha256"],
            "checkpoint_fingerprint": manifest["checkpoint_fingerprint"],
        },
    )
    print(
        f"qwen17_prepared={args.run_dir} rows={len(selection_rows):,} "
        f"validation_rows={len(valid_indices):,}"
    )


def load_teacher(args: argparse.Namespace) -> tuple[Any, Any, Any]:
    required = [args.base_dir / "config.json", args.base_dir / "tokenizer.json"]
    if not any(args.base_dir.glob("*.safetensors")):
        required.append(args.base_dir / "model.safetensors")
    for path in required:
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing Qwen checkpoint file: {path}")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError("CUDA is required. Use --allow-cpu only for debugging.")
    device_map: Any = {"": 0} if torch.cuda.is_available() else {"": "cpu"}
    tokenizer = AutoTokenizer.from_pretrained(
        args.base_dir,
        local_files_only=True,
        trust_remote_code=False,
    )
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"loading_local_teacher={args.base_dir}")
    started = time.monotonic()
    # AutoAWQ 0.2.9 is paired with Transformers 4.51.3 in the isolated
    # environment. That Transformers release uses torch_dtype, not dtype.
    model = AutoModelForCausalLM.from_pretrained(
        args.base_dir,
        local_files_only=True,
        trust_remote_code=False,
        device_map=device_map,
        torch_dtype="auto",
        low_cpu_mem_usage=True,
    )
    model.eval()
    print(
        f"teacher_loaded elapsed_sec={time.monotonic() - started:.1f} "
        f"device={next(model.parameters()).device}"
    )
    return torch, tokenizer, model


def generate_batch(
    torch: Any,
    tokenizer: Any,
    model: Any,
    rows: list[dict[str, Any]],
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    prompts = [render_prompt(tokenizer, str(row["context"])) for row in rows]
    encoded = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=args.max_input_tokens,
    )
    device = next(model.parameters()).device
    encoded = {key: value.to(device) for key, value in encoded.items()}
    input_width = int(encoded["input_ids"].shape[1])
    started = time.monotonic()
    with torch.inference_mode():
        generated = model.generate(
            **encoded,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            repetition_penalty=1.05,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            use_cache=True,
        )
    elapsed = time.monotonic() - started
    outputs: list[dict[str, Any]] = []
    for row, token_ids, prompt_tokens in zip(
        rows,
        generated[:, input_width:],
        encoded["attention_mask"].sum(dim=1).tolist(),
        strict=True,
    ):
        raw = tokenizer.decode(token_ids, skip_special_tokens=True).strip()
        action = parse_action(raw)
        outputs.append(
            {
                "custom_id": row["custom_id"],
                "id": row["id"],
                "true_action": row["true_action"],
                "predicted_action": action,
                "valid": action is not None,
                "raw_output": raw,
                "prompt_tokens": int(prompt_tokens),
                "input_at_token_limit": int(prompt_tokens)
                >= args.max_input_tokens,
                "generated_tokens": int(
                    (token_ids != tokenizer.pad_token_id).sum().item()
                ),
                "batch_elapsed_sec": elapsed,
                "recorded_at_utc": utc_now(),
            }
        )
    return outputs


def latest_predictions(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    return {str(row.get("custom_id", "")): row for row in load_jsonl(path)}


def verify_run_inputs(args: argparse.Namespace) -> dict[str, Any]:
    manifest_path = args.run_dir / "manifest.json"
    selection_path = args.run_dir / "selection.jsonl"
    if not manifest_path.is_file() or not selection_path.is_file():
        raise FileNotFoundError("Run prepare before teacher inference")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if sha256_file(selection_path) != manifest["selection_sha256"]:
        raise RuntimeError("selection.jsonl changed after prepare")
    expected = manifest.get("checkpoint_fingerprint")
    actual = checkpoint_fingerprint(args.base_dir)
    if expected is not None and actual != expected:
        raise RuntimeError("Teacher checkpoint changed after prepare")
    return manifest


def verify_successful_smoke(args: argparse.Namespace, smoke_count: int) -> None:
    path = args.run_dir / "smoke_predictions.jsonl"
    if not path.is_file():
        raise FileNotFoundError("Run a successful smoke test before the pilot")
    rows = latest_predictions(path)
    if len(rows) != smoke_count or not all(
        row.get("valid") for row in rows.values()
    ):
        raise RuntimeError("Smoke predictions are incomplete or invalid")


def inference(args: argparse.Namespace, smoke: bool) -> None:
    manifest = verify_run_inputs(args)
    smoke_count = int(manifest["smoke_count"])
    if not smoke:
        verify_successful_smoke(args, smoke_count)
    selection = load_jsonl(args.run_dir / "selection.jsonl")
    output_path = args.run_dir / ("smoke_predictions.jsonl" if smoke else "predictions.jsonl")
    if smoke:
        if output_path.exists() and not args.force:
            raise FileExistsError(f"Smoke output exists: {output_path}")
        if output_path.exists():
            output_path.unlink()
        pending = selection[:smoke_count]
    else:
        previous = latest_predictions(output_path)
        pending = [
            row
            for row in selection
            if row["custom_id"] not in previous
            or (args.retry_errors and not previous[row["custom_id"]].get("valid"))
        ]
        if args.limit is not None:
            pending = pending[: args.limit]
    if not pending:
        print(f"nothing_to_run output={output_path}")
        return

    append_ledger(
        args.project_dir,
        "smoke_start" if smoke else "run_start",
        {
            "run_dir": str(args.run_dir),
            "pending": len(pending),
            "batch_size": args.batch_size,
            "max_input_tokens": args.max_input_tokens,
            "max_new_tokens": args.max_new_tokens,
        },
    )
    torch, tokenizer, model = load_teacher(args)
    started = time.monotonic()
    completed = 0
    valid = 0
    at_limit = 0
    for offset in range(0, len(pending), args.batch_size):
        batch_rows = pending[offset : offset + args.batch_size]
        results = generate_batch(torch, tokenizer, model, batch_rows, args)
        append_jsonl(output_path, results)
        completed += len(results)
        valid += sum(bool(row["valid"]) for row in results)
        at_limit += sum(bool(row["input_at_token_limit"]) for row in results)
        if completed % args.log_steps < len(results) or completed == len(pending):
            elapsed = time.monotonic() - started
            rate = completed / max(elapsed, 1e-6)
            eta = (len(pending) - completed) / max(rate, 1e-9)
            gpu_mb = (
                torch.cuda.max_memory_allocated() / 1024**2
                if torch.cuda.is_available()
                else 0.0
            )
            print(
                f"teacher_progress={completed:,}/{len(pending):,} "
                f"valid={valid:,} input_at_limit={at_limit:,} "
                f"rows_per_min={rate * 60:.2f} "
                f"elapsed_min={elapsed / 60:.1f} eta_min={eta / 60:.1f} "
                f"gpu_peak_mb={gpu_mb:.0f}"
            )
    elapsed = time.monotonic() - started
    append_ledger(
        args.project_dir,
        "smoke_complete" if smoke else "run_complete",
        {
            "run_dir": str(args.run_dir),
            "rows": completed,
            "valid": valid,
            "input_at_token_limit": at_limit,
            "elapsed_min": elapsed / 60,
            "output": str(output_path),
        },
    )
    if smoke:
        for row in latest_predictions(output_path).values():
            print(
                f"smoke id={row['id']} truth={row['true_action']} "
                f"prediction={row['predicted_action']} raw={row['raw_output']!r}"
            )
        if valid != completed:
            raise RuntimeError("Smoke produced an invalid action label")


def score(args: argparse.Namespace) -> None:
    selection_rows = load_jsonl(args.run_dir / "selection.jsonl")
    selection = {row["custom_id"]: row for row in selection_rows}
    predictions = latest_predictions(args.run_dir / "predictions.jsonl")
    valid_rows: list[tuple[dict[str, Any], dict[str, Any]]] = []
    invalid_rows: list[dict[str, Any]] = []
    for custom_id, selected in selection.items():
        predicted = predictions.get(custom_id)
        if not predicted:
            invalid_rows.append({"custom_id": custom_id, "error": "missing"})
        elif not predicted.get("valid") or predicted.get("predicted_action") not in ACTION_TO_INDEX:
            invalid_rows.append(
                {
                    "custom_id": custom_id,
                    "error": "invalid_output",
                    "raw_output": predicted.get("raw_output"),
                }
            )
        else:
            valid_rows.append((selected, predicted))
    if not valid_rows:
        raise RuntimeError("No valid teacher predictions")

    y_true = np.asarray(
        [ACTION_TO_INDEX[selected["true_action"]] for selected, _ in valid_rows]
    )
    y_pred = np.asarray(
        [ACTION_TO_INDEX[predicted["predicted_action"]] for _, predicted in valid_rows]
    )
    weights = np.asarray(
        [float(selected["importance_weight"]) for selected, _ in valid_rows]
    )
    indices = np.arange(len(ACTIONS))
    raw_macro = f1_score(
        y_true, y_pred, labels=indices, average="macro", zero_division=0
    )
    weighted_macro = f1_score(
        y_true,
        y_pred,
        labels=indices,
        average="macro",
        sample_weight=weights,
        zero_division=0,
    )
    per_class = f1_score(
        y_true,
        y_pred,
        labels=indices,
        average=None,
        sample_weight=weights,
        zero_division=0,
    )
    coverage = len(valid_rows) / len(selection_rows)
    if coverage < args.gate_coverage:
        decision = "finish_or_retry_invalid_predictions"
    elif weighted_macro >= args.gate_macro_f1:
        decision = "proceed_to_distillation_and_ensemble"
    elif weighted_macro >= BASELINE_VALIDATION_MACRO_F1:
        decision = "analyze_complementarity_only"
    else:
        decision = "stop_teacher_expansion"
    metrics = {
        "scored_at_utc": utc_now(),
        "model_repo": MODEL_REPO,
        "prompt_version": PROMPT_VERSION,
        "selected_rows": len(selection_rows),
        "valid_predictions": len(valid_rows),
        "coverage": coverage,
        "raw_balanced_macro_f1": float(raw_macro),
        "estimated_full_prior_macro_f1": float(weighted_macro),
        "raw_accuracy": float(accuracy_score(y_true, y_pred)),
        "weighted_accuracy": float(
            accuracy_score(y_true, y_pred, sample_weight=weights)
        ),
        "estimated_full_prior_per_class_f1": {
            action: float(value)
            for action, value in zip(ACTIONS, per_class, strict=True)
        },
        "weighted_confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=indices, sample_weight=weights
        ).tolist(),
        "baseline_validation_macro_f1": BASELINE_VALIDATION_MACRO_F1,
        "delta_vs_qwen15_validation": float(
            weighted_macro - BASELINE_VALIDATION_MACRO_F1
        ),
        "quality_gate": {
            "macro_f1_threshold": args.gate_macro_f1,
            "coverage_threshold": args.gate_coverage,
            "decision": decision,
        },
    }
    write_json(args.run_dir / "metrics.json", metrics)
    write_jsonl(args.run_dir / "score_failures.jsonl", invalid_rows)
    with (args.run_dir / "teacher_predictions.csv").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["id", "true_action", "predicted_action", "raw_output"],
        )
        writer.writeheader()
        for selected, predicted in valid_rows:
            writer.writerow(
                {
                    "id": selected["id"],
                    "true_action": selected["true_action"],
                    "predicted_action": predicted["predicted_action"],
                    "raw_output": predicted["raw_output"],
                }
            )
    append_ledger(
        args.project_dir,
        "score",
        {
            "run_dir": str(args.run_dir),
            "coverage": coverage,
            "raw_macro_f1": raw_macro,
            "estimated_full_prior_macro_f1": weighted_macro,
            "decision": decision,
        },
    )
    print(
        f"teacher_score coverage={coverage:.4f} raw_macro_f1={raw_macro:.6f} "
        f"estimated_full_prior_macro_f1={weighted_macro:.6f}"
    )
    print("teacher_validation_per_class_f1:")
    for action, value in zip(ACTIONS, per_class, strict=True):
        print(f"  {action:18s} {value:.6f}")
    print(f"decision={decision}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "smoke", "run", "score"))
    parser.add_argument("--project-dir", type=Path, default=Path.cwd())
    parser.add_argument("--data-dir", type=Path, default=Path("./data"))
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=Path("./artifacts/pretrained/qwen3-8b-awq"),
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path("./artifacts/qwen_teacher_17/pilot_v1"),
    )
    parser.add_argument("--per-class", type=int, default=100)
    parser.add_argument("--valid-size", type=float, default=0.20)
    parser.add_argument("--recent-events", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-input-tokens", type=int, default=2048)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--smoke-count", type=int, default=3)
    parser.add_argument("--log-steps", type=int, default=20)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--gate-macro-f1", type=float, default=0.75)
    parser.add_argument("--gate-coverage", type=float, default=0.98)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--retry-errors", action="store_true")
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    args.project_dir = args.project_dir.resolve()
    args.data_dir = args.data_dir.resolve()
    args.base_dir = args.base_dir.resolve()
    args.run_dir = args.run_dir.resolve()
    return args


def main() -> None:
    args = parse_args()
    if args.mode == "prepare":
        prepare(args)
    elif args.mode == "smoke":
        inference(args, smoke=True)
    elif args.mode == "run":
        inference(args, smoke=False)
    else:
        score(args)


if __name__ == "__main__":
    main()
