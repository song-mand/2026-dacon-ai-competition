"""Experiment 16: API-teacher pilot with persistent provenance and metrics.

The evaluator remains fully offline. This tool uses the OpenAI API only
during development to evaluate a teacher and create auxiliary supervision for
a local student. API keys are never written to files.

Workflow: prepare -> smoke -> submit -> status -> download -> score -> cleanup
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit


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
ACTION_GROUPS = ("inspect", "modify", "execute", "decide")
ACTION_TO_GROUP = {
    **{action: "inspect" for action in ACTIONS[:4]},
    **{action: "modify" for action in ACTIONS[4:7]},
    **{action: "execute" for action in ACTIONS[7:10]},
    **{action: "decide" for action in ACTIONS[10:]},
}
TARGET_TYPES = (
    "known_file",
    "known_directory",
    "content_pattern",
    "path_pattern",
    "command_or_test",
    "external_information",
    "no_target",
    "unclear",
)
WORKFLOW_STAGES = (
    "inspect",
    "locate",
    "modify",
    "create",
    "execute",
    "verify",
    "plan",
    "clarify",
    "research",
    "answer",
)

PROMPT_VERSION = "api16-immediate-action-v1"
SCHEMA_VERSION = 1
DEFAULT_MODEL = "gpt-5.6-terra"
ENDPOINT = "/v1/chat/completions"
MODEL_PRICING_USD_PER_MILLION = {
    "gpt-5.6-sol": {"input": 5.0, "output": 30.0},
    "gpt-5.6-terra": {"input": 2.5, "output": 15.0},
    "gpt-5.6-luna": {"input": 1.0, "output": 6.0},
}

SYSTEM_PROMPT = """You are a high-precision classifier for a coding-agent trace.
Predict the single immediate next action that the assistant will take. Never
predict a future result or a later action. Use only the supplied session,
history, workspace, and current request.

Operational labels:
- read_file: inspect the contents of a known file.
- grep_search: search inside files for a literal or regex content pattern.
- list_directory: inspect the direct contents of a known directory.
- glob_pattern: find paths using wildcard or filename/path patterns.
- edit_file: directly modify an existing file.
- write_file: create a new file or replace a complete file.
- apply_patch: apply a structured diff to one or more existing files.
- run_bash: execute a general shell command that is not a test or lint.
- run_tests: execute a test suite or targeted tests.
- lint_or_typecheck: run linting, formatting checks, or type checking.
- ask_user: clarification is required before meaningful progress is possible.
- plan_task: formulate or update a multi-step plan before implementation.
- web_search: retrieve current or external information from the internet.
- respond_only: answer without invoking a tool.

Distinguish close labels from the concrete next operation, not broad intent.
Locating unknown filenames is glob_pattern; searching contents is grep_search;
viewing a known directory is list_directory; viewing a known file is read_file.
Generic execution is run_bash, tests are run_tests, and static checks are
lint_or_typecheck. ask_user requires a real blocker; plan_task is for work that
can proceed without clarification.

Use these action groups exactly: inspect = read_file, grep_search,
list_directory, glob_pattern; modify = edit_file, write_file, apply_patch;
execute = run_bash, run_tests, lint_or_typecheck; decide = ask_user, plan_task,
web_search, respond_only. target_type describes what the immediate action
operates on. workflow_stage describes its immediate role in the workflow.

Return strict JSON matching the supplied schema. Assign integer likelihood
scores from 0 to 100 for every action and make them sum to 100. action must be
the highest score and runner_up must be a different second-best label.
"""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def safe_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def safe_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as file:
        for line_no, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: expected a JSON object")
            rows.append(row)
    return rows


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
            file.write("\n")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_labels(path: Path) -> dict[str, str]:
    labels: dict[str, str] = {}
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != ["id", "action"]:
            raise ValueError(f"Unexpected label columns: {reader.fieldnames}")
        for row in reader:
            if row["action"] not in ACTION_TO_INDEX:
                raise ValueError(f"Unknown action: {row['action']}")
            labels[row["id"]] = row["action"]
    return labels


def session_id(sample_id: str) -> str:
    marker = "-step_"
    return sample_id.split(marker, 1)[0] if marker in sample_id else sample_id


def current_prompt(sample: dict[str, Any]) -> str:
    value = sample.get("current_prompt", "")
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return str(value.get("content", ""))
    return str(value or "")


def serialize_context(sample: dict[str, Any], recent_events: int = 12) -> str:
    """Compact full context while keeping the current request last."""
    meta = safe_dict(sample.get("session_meta"))
    workspace = safe_dict(meta.get("workspace"))
    compact_meta = {
        "user_tier": meta.get("user_tier"),
        "language_pref": meta.get("language_pref"),
        "budget_tokens_remaining": meta.get("budget_tokens_remaining"),
        "turn_index": meta.get("turn_index"),
        "elapsed_session_sec": meta.get("elapsed_session_sec"),
    }
    compact_workspace = {
        "language_mix": workspace.get("language_mix", {}),
        "loc": workspace.get("loc"),
        "git_dirty": workspace.get("git_dirty"),
        "last_ci_status": workspace.get("last_ci_status"),
        "open_files": safe_list(workspace.get("open_files"))[-12:],
    }
    parts = [
        "SESSION_META=" + json.dumps(compact_meta, ensure_ascii=False, sort_keys=True),
        "WORKSPACE="
        + json.dumps(compact_workspace, ensure_ascii=False, sort_keys=True),
        "HISTORY_CHRONOLOGICAL:",
    ]
    for event in safe_list(sample.get("history"))[-recent_events:]:
        if not isinstance(event, dict):
            continue
        if event.get("role") == "user":
            parts.append("USER: " + str(event.get("content", ""))[:1200])
        elif event.get("role") == "assistant_action":
            name = str(event.get("name", "unknown"))
            arguments = json.dumps(
                event.get("args", {}), ensure_ascii=False, sort_keys=True
            )[:800]
            result = str(event.get("result_summary", ""))[:900]
            parts.append(f"ASSISTANT_ACTION={name} ARGS={arguments} RESULT={result}")
    parts.append("CURRENT_USER_REQUEST: " + current_prompt(sample)[:3000])
    return "\n".join(parts)


def response_schema() -> dict[str, Any]:
    score_properties = {
        action: {"type": "integer", "minimum": 0, "maximum": 100}
        for action in ACTIONS
    }
    return {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": list(ACTIONS)},
            "runner_up": {"type": "string", "enum": list(ACTIONS)},
            "confidence": {"type": "integer", "minimum": 0, "maximum": 100},
            "scores": {
                "type": "object",
                "properties": score_properties,
                "required": list(ACTIONS),
                "additionalProperties": False,
            },
            "action_group": {"type": "string", "enum": list(ACTION_GROUPS)},
            "target_type": {"type": "string", "enum": list(TARGET_TYPES)},
            "workflow_stage": {"type": "string", "enum": list(WORKFLOW_STAGES)},
            "requested_change": {"type": "boolean"},
            "needs_clarification": {"type": "boolean"},
            "external_information_required": {"type": "boolean"},
            "prior_action_failed": {"type": "boolean"},
        },
        "required": [
            "action",
            "runner_up",
            "confidence",
            "scores",
            "action_group",
            "target_type",
            "workflow_stage",
            "requested_change",
            "needs_clarification",
            "external_information_required",
            "prior_action_failed",
        ],
        "additionalProperties": False,
    }


def request_body(
    context: str,
    model: str,
    reasoning_effort: str,
    max_completion_tokens: int,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": context},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "coding_agent_action_prediction",
                "strict": True,
                "schema": response_schema(),
            },
        },
        "max_completion_tokens": max_completion_tokens,
        "store": False,
    }
    if reasoning_effort != "none":
        body["reasoning_effort"] = reasoning_effort
    return body


def append_ledger(project_dir: Path, event: str, details: dict[str, Any]) -> None:
    ledger = project_dir / "analysis" / "api_16" / "API_RUN_LEDGER.md"
    ledger.parent.mkdir(parents=True, exist_ok=True)
    if not ledger.exists():
        ledger.write_text(
            "# API Experiment 16 Run Ledger\n\n"
            "API keys are never recorded. Times are UTC.\n\n",
            encoding="utf-8",
        )
    safe_details = {
        key: value
        for key, value in details.items()
        if "key" not in key.lower() and "authorization" not in key.lower()
    }
    with ledger.open("a", encoding="utf-8") as file:
        file.write(f"## {utc_now()} — {event}\n\n")
        file.write("    " + json.dumps(safe_details, ensure_ascii=False, sort_keys=True))
        file.write("\n\n")


def prepare(args: argparse.Namespace) -> None:
    requests_path = args.run_dir / "requests.jsonl"
    selection_path = args.run_dir / "selection.jsonl"
    manifest_path = args.run_dir / "manifest.json"
    existing = [path for path in (requests_path, selection_path, manifest_path) if path.exists()]
    if (args.run_dir / "batch_state.json").exists():
        raise FileExistsError(
            "This run already has Batch API state. Use a new RUN_NAME_16."
        )
    if existing and not args.force:
        raise FileExistsError(
            f"Pilot files already exist ({existing[0]}). Use --force intentionally."
        )
    if (args.input_price_per_million is None) != (
        args.output_price_per_million is None
    ):
        raise ValueError("Set both input and output prices, or neither")
    pricing = MODEL_PRICING_USD_PER_MILLION.get(args.model)
    if args.input_price_per_million is not None:
        pricing = {
            "input": args.input_price_per_million,
            "output": args.output_price_per_million,
        }

    samples = load_jsonl(args.data_dir / "train.jsonl")
    label_map = load_labels(args.data_dir / "train_labels.csv")
    sample_ids = [str(sample.get("id", "")) for sample in samples]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("Duplicate sample ids in train.jsonl")
    labels = np.asarray(
        [ACTION_TO_INDEX[label_map[sample_id]] for sample_id in sample_ids],
        dtype=np.int64,
    )
    groups = np.asarray([session_id(sample_id) for sample_id in sample_ids])
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=args.valid_size, random_state=args.seed
    )
    train_indices, valid_indices = next(splitter.split(labels, labels, groups=groups))
    if set(groups[train_indices]) & set(groups[valid_indices]):
        raise RuntimeError("Session leakage detected in validation split")

    rng = np.random.default_rng(args.seed)
    selected_indices: list[int] = []
    full_counts: dict[str, int] = {}
    selected_counts: dict[str, int] = {}
    for action_index, action in enumerate(ACTIONS):
        candidates = valid_indices[labels[valid_indices] == action_index].copy()
        rng.shuffle(candidates)
        selected = candidates[: min(args.per_class, len(candidates))]
        if len(selected) == 0:
            raise RuntimeError(f"No validation samples for {action}")
        selected_indices.extend(int(value) for value in selected)
        full_counts[action] = int(len(candidates))
        selected_counts[action] = int(len(selected))
    rng.shuffle(selected_indices)

    request_rows: list[dict[str, Any]] = []
    selection_rows: list[dict[str, Any]] = []
    approximate_input_characters = 0
    approximate_input_utf8_bytes = 0
    for ordinal, selected_index in enumerate(selected_indices, start=1):
        sample = samples[selected_index]
        sample_id = sample_ids[selected_index]
        true_action = ACTIONS[int(labels[selected_index])]
        context = serialize_context(sample, args.recent_events)
        custom_id = f"api16-{ordinal:06d}"
        request_rows.append(
            {
                "custom_id": custom_id,
                "method": "POST",
                "url": ENDPOINT,
                "body": request_body(
                    context,
                    args.model,
                    args.reasoning_effort,
                    args.max_completion_tokens,
                ),
            }
        )
        selection_rows.append(
            {
                "custom_id": custom_id,
                "id": sample_id,
                "true_action": true_action,
                "session_id": session_id(sample_id),
                "full_validation_class_count": full_counts[true_action],
                "selected_class_count": selected_counts[true_action],
                "importance_weight": full_counts[true_action]
                / selected_counts[true_action],
                "context_sha256": hashlib.sha256(context.encode("utf-8")).hexdigest(),
            }
        )
        approximate_input_characters += len(SYSTEM_PROMPT) + len(context)
        approximate_input_utf8_bytes += len(SYSTEM_PROMPT.encode("utf-8")) + len(
            context.encode("utf-8")
        )

    args.run_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(requests_path, request_rows)
    write_jsonl(selection_path, selection_rows)
    rough_usage_upper_bound = {
        "prompt_tokens": approximate_input_utf8_bytes // 4,
        "completion_tokens": len(request_rows) * args.max_completion_tokens,
    }
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "prompt_version": PROMPT_VERSION,
        "created_at_utc": utc_now(),
        "model": args.model,
        "reasoning_effort": args.reasoning_effort,
        "max_completion_tokens": args.max_completion_tokens,
        "endpoint": ENDPOINT,
        "seed": args.seed,
        "valid_size": args.valid_size,
        "recent_events": args.recent_events,
        "per_class": args.per_class,
        "smoke_count": args.smoke_count,
        "train_rows": len(samples),
        "train_split_rows": int(len(train_indices)),
        "validation_split_rows": int(len(valid_indices)),
        "validation_sessions": int(len(set(groups[valid_indices]))),
        "request_count": len(request_rows),
        "full_validation_class_counts": full_counts,
        "selected_class_counts": selected_counts,
        "approximate_input_characters": approximate_input_characters,
        "approximate_input_utf8_bytes": approximate_input_utf8_bytes,
        "rough_input_tokens_char_div_4": approximate_input_characters // 4,
        "rough_input_tokens_utf8_bytes_div_4": approximate_input_utf8_bytes // 4,
        "pricing_usd_per_million_tokens": pricing,
        "batch_price_multiplier": 0.5,
        "rough_batch_cost_if_max_output_usd": estimated_cost_usd(
            rough_usage_upper_bound, pricing, 0.5
        ),
        "train_jsonl_sha256": sha256_file(args.data_dir / "train.jsonl"),
        "train_labels_sha256": sha256_file(args.data_dir / "train_labels.csv"),
        "requests_bytes": requests_path.stat().st_size,
        "api_key_recorded": False,
        "provenance": {
            "provider": "OpenAI",
            "purpose": "teacher evaluation for offline student distillation",
            "evaluation_api_calls": False,
            "docs": [
                "https://developers.openai.com/api/docs/models/gpt-5.6-terra",
                "https://developers.openai.com/api/docs/guides/batch",
                "https://developers.openai.com/api/docs/guides/structured-outputs",
                "https://developers.openai.com/api/docs/guides/your-data",
            ],
        },
    }
    manifest["requests_sha256"] = sha256_file(requests_path)
    write_json(manifest_path, manifest)
    append_ledger(
        args.project_dir,
        "prepare",
        {
            "run_dir": str(args.run_dir),
            "model": args.model,
            "prompt_version": PROMPT_VERSION,
            "requests": len(request_rows),
            "requests_sha256": manifest["requests_sha256"],
            "rough_input_tokens": manifest[
                "rough_input_tokens_utf8_bytes_div_4"
            ],
            "rough_batch_cost_if_max_output_usd": manifest[
                "rough_batch_cost_if_max_output_usd"
            ],
        },
    )
    print(
        f"api16_prepared={args.run_dir} requests={len(request_rows):,} "
        f"model={args.model} "
        f"rough_input_tokens={manifest['rough_input_tokens_utf8_bytes_div_4']:,}"
    )
    print(f"requests_file={requests_path} bytes={requests_path.stat().st_size:,}")


def ensure_api_key() -> None:
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Export it only in the current shell; "
            "never place it in code, logs, or the submission ZIP."
        )


def openai_client() -> Any:
    ensure_api_key()
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError(
            "The openai package is required. Run scripts/setup_api_teacher_16.sh"
        ) from exc
    return OpenAI()


def api_object_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if hasattr(value, "to_dict"):
        return value.to_dict()
    raise TypeError(f"Cannot serialize API object: {type(value)!r}")


def read_requests(path: Path) -> list[dict[str, Any]]:
    rows = load_jsonl(path)
    for row in rows:
        if row.get("url") != ENDPOINT:
            raise ValueError(f"Unexpected request endpoint: {row.get('url')}")
    return rows


def validate_annotation(annotation: Any) -> None:
    if not isinstance(annotation, dict):
        raise ValueError("Teacher annotation is not an object")
    if annotation.get("action") not in ACTION_TO_INDEX:
        raise ValueError(f"Invalid action: {annotation.get('action')}")
    if annotation.get("runner_up") not in ACTION_TO_INDEX:
        raise ValueError(f"Invalid runner_up: {annotation.get('runner_up')}")
    scores = annotation.get("scores")
    if not isinstance(scores, dict) or set(scores) != set(ACTIONS):
        raise ValueError("Teacher scores do not contain all 14 actions")
    for action, value in scores.items():
        if not isinstance(value, int) or not 0 <= value <= 100:
            raise ValueError(f"Invalid score for {action}: {value}")
    if sum(scores.values()) != 100:
        raise ValueError(f"Teacher scores must sum to 100: {sum(scores.values())}")
    confidence = annotation.get("confidence")
    if not isinstance(confidence, int) or not 0 <= confidence <= 100:
        raise ValueError(f"Invalid confidence: {confidence}")
    action = annotation["action"]
    runner_up = annotation["runner_up"]
    if runner_up == action:
        raise ValueError("runner_up must differ from action")
    if scores[action] != max(scores.values()):
        raise ValueError("action does not have the highest score")
    runner_scores = [value for label, value in scores.items() if label != action]
    if scores[runner_up] != max(runner_scores):
        raise ValueError("runner_up does not have the second-highest score")
    if annotation.get("action_group") not in ACTION_GROUPS:
        raise ValueError("Invalid action_group")
    if annotation["action_group"] != ACTION_TO_GROUP[action]:
        raise ValueError("action_group is inconsistent with action")
    if annotation.get("target_type") not in TARGET_TYPES:
        raise ValueError("Invalid target_type")
    if annotation.get("workflow_stage") not in WORKFLOW_STAGES:
        raise ValueError("Invalid workflow_stage")


def extract_annotation(response_body: dict[str, Any]) -> dict[str, Any]:
    choices = response_body.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("API response has no choices")
    message = safe_dict(choices[0]).get("message")
    content = safe_dict(message).get("content")
    if not isinstance(content, str):
        raise ValueError("API response message content is not text")
    annotation = json.loads(content)
    validate_annotation(annotation)
    return annotation


def usage_from_body(body: dict[str, Any]) -> dict[str, int]:
    usage = safe_dict(body.get("usage"))
    return {
        "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
        "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
        "total_tokens": int(usage.get("total_tokens", 0) or 0),
    }


def estimated_cost_usd(
    usage: dict[str, int],
    pricing: dict[str, float] | None,
    multiplier: float = 1.0,
) -> float | None:
    if not pricing:
        return None
    input_cost = usage.get("prompt_tokens", 0) * pricing["input"] / 1_000_000
    output_cost = usage.get("completion_tokens", 0) * pricing["output"] / 1_000_000
    return float((input_cost + output_cost) * multiplier)


def smoke(args: argparse.Namespace) -> None:
    output_path = args.run_dir / "smoke_output.jsonl"
    if output_path.exists() and not args.force:
        raise FileExistsError(
            f"Smoke output already exists: {output_path}. Use --force intentionally."
        )
    manifest = json.loads(
        (args.run_dir / "manifest.json").read_text(encoding="utf-8")
    )
    smoke_count = int(manifest["smoke_count"])
    client = openai_client()
    requests = read_requests(args.run_dir / "requests.jsonl")[:smoke_count]
    selection = {
        row["custom_id"]: row
        for row in load_jsonl(args.run_dir / "selection.jsonl")
    }
    output_rows: list[dict[str, Any]] = []
    total_usage: Counter[str] = Counter()
    for request in requests:
        custom_id = request["custom_id"]
        try:
            response = client.chat.completions.create(**request["body"])
            body = api_object_dict(response)
            total_usage.update(usage_from_body(body))
            annotation = extract_annotation(body)
            print(
                f"smoke id={selection[custom_id]['id']} "
                f"truth={selection[custom_id]['true_action']} "
                f"prediction={annotation['action']} "
                f"confidence={annotation['confidence']}"
            )
            output_rows.append(
                {
                    "custom_id": custom_id,
                    "response": {"status_code": 200, "body": body},
                    "error": None,
                }
            )
        except Exception as exc:
            print(
                f"smoke_error custom_id={custom_id} "
                f"type={type(exc).__name__}: {exc}"
            )
            output_rows.append(
                {
                    "custom_id": custom_id,
                    "response": None,
                    "error": {"type": type(exc).__name__, "message": str(exc)},
                }
            )
    write_jsonl(output_path, output_rows)
    successful = sum(row["error"] is None for row in output_rows)
    smoke_cost = estimated_cost_usd(
        dict(total_usage), manifest.get("pricing_usd_per_million_tokens")
    )
    append_ledger(
        args.project_dir,
        "smoke",
        {
            "run_dir": str(args.run_dir),
            "requests": len(requests),
            "successful": successful,
            "usage": dict(total_usage),
            "estimated_cost_usd": smoke_cost,
            "output": str(output_path),
        },
    )
    if successful != len(requests):
        raise RuntimeError("Smoke request failed; do not submit the paid batch")
    print(
        f"smoke_completed={output_path} usage={dict(total_usage)} "
        f"estimated_cost_usd={smoke_cost}"
    )


def submit(args: argparse.Namespace) -> None:
    state_path = args.run_dir / "batch_state.json"
    requests_path = args.run_dir / "requests.jsonl"
    manifest_path = args.run_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("Run prepare before submit")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if sha256_file(requests_path) != manifest["requests_sha256"]:
        raise ValueError("requests.jsonl changed after prepare")
    smoke_path = args.run_dir / "smoke_output.jsonl"
    if not smoke_path.is_file():
        raise FileNotFoundError("Run a successful smoke test before submit")
    smoke_rows = load_jsonl(smoke_path)
    if len(smoke_rows) != int(manifest["smoke_count"]):
        raise RuntimeError("Smoke result count does not match the manifest")
    for row in smoke_rows:
        response = safe_dict(row.get("response"))
        if row.get("error") or int(response.get("status_code", 0) or 0) != 200:
            raise RuntimeError("Smoke results contain an API failure")
        extract_annotation(safe_dict(response.get("body")))

    state: dict[str, Any] | None = None
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state.get("batch_id"):
            raise FileExistsError(
                f"Existing batch_id={state['batch_id']}. Use a new RUN_NAME_16 "
                "instead of duplicating a paid submission."
            )

    client = openai_client()
    input_file_id = state.get("input_file_id") if state else None
    if not input_file_id:
        with requests_path.open("rb") as file:
            input_file = client.files.create(file=file, purpose="batch")
        input_file_id = input_file.id
        state = {
            "submitted_at_utc": utc_now(),
            "input_file_id": input_file_id,
            "batch_id": None,
            "status": "input_uploaded",
            "model": manifest["model"],
            "prompt_version": manifest["prompt_version"],
            "requests_sha256": manifest["requests_sha256"],
            "request_count": manifest["request_count"],
            "api_key_recorded": False,
        }
        write_json(state_path, state)
    assert state is not None
    try:
        batch = client.batches.create(
            input_file_id=input_file_id,
            endpoint=ENDPOINT,
            completion_window="24h",
            metadata={
                "experiment": "api_teacher_16",
                "prompt_version": PROMPT_VERSION,
                "run_name": args.run_dir.name[:64],
            },
        )
    except Exception:
        append_ledger(args.project_dir, "submit_failed_after_upload", state)
        raise
    batch_dict = api_object_dict(batch)
    state.update(
        {
            "batch_id": batch.id,
            "status": batch.status,
            "batch": batch_dict,
        }
    )
    write_json(state_path, state)
    append_ledger(
        args.project_dir,
        "submit",
        {
            "run_dir": str(args.run_dir),
            "input_file_id": input_file_id,
            "batch_id": batch.id,
            "status": batch.status,
            "request_count": manifest["request_count"],
            "model": manifest["model"],
        },
    )
    print(
        f"batch_submitted id={batch.id} input_file_id={input_file_id} "
        f"status={batch.status} requests={manifest['request_count']:,}"
    )


def load_batch_state(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "batch_state.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing batch state: {path}")
    state = json.loads(path.read_text(encoding="utf-8"))
    if not state.get("batch_id"):
        raise ValueError("Batch creation did not finish; batch_id is missing")
    return state


def refresh_status(
    args: argparse.Namespace, record_ledger: bool = True
) -> tuple[Any, dict[str, Any]]:
    client = openai_client()
    state = load_batch_state(args.run_dir)
    previous_status = state.get("status")
    batch = client.batches.retrieve(state["batch_id"])
    batch_dict = api_object_dict(batch)
    state.update(
        {
            "status_checked_at_utc": utc_now(),
            "status": batch.status,
            "output_file_id": getattr(batch, "output_file_id", None),
            "error_file_id": getattr(batch, "error_file_id", None),
            "batch": batch_dict,
        }
    )
    write_json(args.run_dir / "batch_state.json", state)
    write_json(args.run_dir / "batch_status.json", batch_dict)
    if record_ledger and previous_status != batch.status:
        append_ledger(
            args.project_dir,
            "status_change",
            {
                "run_dir": str(args.run_dir),
                "batch_id": state["batch_id"],
                "previous_status": previous_status,
                "status": batch.status,
                "request_counts": batch_dict.get("request_counts"),
                "output_file_id": state.get("output_file_id"),
                "error_file_id": state.get("error_file_id"),
            },
        )
    print(
        f"batch_status id={state['batch_id']} status={batch.status} "
        f"counts={batch_dict.get('request_counts')}"
    )
    return client, state


def status(args: argparse.Namespace) -> None:
    refresh_status(args)


def file_response_text(response: Any) -> str:
    value = getattr(response, "text", None)
    if isinstance(value, str):
        return value
    value = getattr(response, "content", None)
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, str):
        return value
    if hasattr(response, "read"):
        value = response.read()
        return value.decode("utf-8") if isinstance(value, bytes) else str(value)
    raise TypeError(f"Unsupported file response type: {type(response)!r}")


def download(args: argparse.Namespace) -> None:
    client, state = refresh_status(args)
    if state["status"] != "completed":
        raise RuntimeError(f"Batch is not completed: status={state['status']}")
    output_file_id = state.get("output_file_id")
    if not output_file_id:
        raise RuntimeError("Completed batch has no output_file_id")
    output_path = args.run_dir / "batch_output.jsonl"
    output_path.write_text(
        file_response_text(client.files.content(output_file_id)),
        encoding="utf-8",
    )
    error_path: Path | None = None
    if state.get("error_file_id"):
        error_path = args.run_dir / "batch_errors.jsonl"
        error_path.write_text(
            file_response_text(client.files.content(state["error_file_id"])),
            encoding="utf-8",
        )
    state.update(
        {
            "downloaded_at_utc": utc_now(),
            "local_output": str(output_path),
            "local_output_sha256": sha256_file(output_path),
            "local_errors": str(error_path) if error_path else None,
        }
    )
    write_json(args.run_dir / "batch_state.json", state)
    append_ledger(
        args.project_dir,
        "download",
        {
            "run_dir": str(args.run_dir),
            "batch_id": state["batch_id"],
            "output_file_id": output_file_id,
            "output": str(output_path),
            "output_sha256": state["local_output_sha256"],
            "error_file_id": state.get("error_file_id"),
        },
    )
    print(
        f"batch_downloaded={output_path} bytes={output_path.stat().st_size:,} "
        f"errors={error_path}"
    )


def normalized_teacher_probabilities(annotation: dict[str, Any]) -> list[float]:
    values = np.asarray(
        [annotation["scores"][action] for action in ACTIONS], dtype=np.float64
    )
    total = float(values.sum())
    if total <= 0:
        values[ACTION_TO_INDEX[annotation["action"]]] = 1.0
        total = 1.0
    return (values / total).astype(np.float32).tolist()


def score(args: argparse.Namespace) -> None:
    selection_rows = load_jsonl(args.run_dir / "selection.jsonl")
    selection = {row["custom_id"]: row for row in selection_rows}
    output_rows = load_jsonl(args.run_dir / "batch_output.jsonl")
    seen: set[str] = set()
    annotations: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, str]] = []
    failures: list[dict[str, Any]] = []
    total_usage: Counter[str] = Counter()

    for row in output_rows:
        custom_id = str(row.get("custom_id", ""))
        if custom_id not in selection:
            failures.append({"custom_id": custom_id, "error": "unknown_custom_id"})
            continue
        if custom_id in seen:
            failures.append({"custom_id": custom_id, "error": "duplicate_custom_id"})
            continue
        seen.add(custom_id)
        response = safe_dict(row.get("response"))
        if row.get("error") or int(response.get("status_code", 0) or 0) != 200:
            failures.append(
                {
                    "custom_id": custom_id,
                    "id": selection[custom_id]["id"],
                    "error": row.get("error") or response,
                }
            )
            continue
        body = safe_dict(response.get("body"))
        try:
            annotation = extract_annotation(body)
        except Exception as exc:
            failures.append(
                {
                    "custom_id": custom_id,
                    "id": selection[custom_id]["id"],
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            continue
        total_usage.update(usage_from_body(body))
        selected = selection[custom_id]
        annotations.append(
            {
                "custom_id": custom_id,
                "id": selected["id"],
                "true_action": selected["true_action"],
                "importance_weight": selected["importance_weight"],
                "teacher": annotation,
                "teacher_probabilities": normalized_teacher_probabilities(annotation),
                "usage": safe_dict(body.get("usage")),
            }
        )
        prediction_rows.append(
            {
                "id": selected["id"],
                "true_action": selected["true_action"],
                "predicted_action": annotation["action"],
                "runner_up": annotation["runner_up"],
                "confidence": str(annotation["confidence"]),
            }
        )

    missing = sorted(set(selection) - seen)
    failures.extend(
        {
            "custom_id": custom_id,
            "id": selection[custom_id]["id"],
            "error": "missing_from_batch_output",
        }
        for custom_id in missing
    )
    if not annotations:
        raise RuntimeError("No valid teacher annotations to score")

    y_true = np.asarray(
        [ACTION_TO_INDEX[row["true_action"]] for row in annotations],
        dtype=np.int64,
    )
    y_pred = np.asarray(
        [ACTION_TO_INDEX[row["teacher"]["action"]] for row in annotations],
        dtype=np.int64,
    )
    weights = np.asarray(
        [float(row["importance_weight"]) for row in annotations],
        dtype=np.float64,
    )
    label_indices = np.arange(len(ACTIONS))
    raw_macro = f1_score(
        y_true, y_pred, labels=label_indices, average="macro", zero_division=0
    )
    weighted_macro = f1_score(
        y_true,
        y_pred,
        labels=label_indices,
        average="macro",
        sample_weight=weights,
        zero_division=0,
    )
    raw_per_class = f1_score(
        y_true, y_pred, labels=label_indices, average=None, zero_division=0
    )
    weighted_per_class = f1_score(
        y_true,
        y_pred,
        labels=label_indices,
        average=None,
        sample_weight=weights,
        zero_division=0,
    )
    coverage = len(annotations) / len(selection_rows)
    gate_passed = (
        weighted_macro >= args.gate_macro_f1
        and coverage >= args.gate_coverage
    )
    manifest = json.loads(
        (args.run_dir / "manifest.json").read_text(encoding="utf-8")
    )
    metrics = {
        "scored_at_utc": utc_now(),
        "model": manifest["model"],
        "prompt_version": manifest["prompt_version"],
        "selected_rows": len(selection_rows),
        "valid_annotations": len(annotations),
        "failures": len(failures),
        "coverage": coverage,
        "raw_balanced_sample_macro_f1": float(raw_macro),
        "estimated_full_prior_macro_f1": float(weighted_macro),
        "raw_accuracy": float(accuracy_score(y_true, y_pred)),
        "weighted_accuracy": float(
            accuracy_score(y_true, y_pred, sample_weight=weights)
        ),
        "raw_per_class_f1": {
            action: float(value)
            for action, value in zip(ACTIONS, raw_per_class, strict=True)
        },
        "estimated_full_prior_per_class_f1": {
            action: float(value)
            for action, value in zip(ACTIONS, weighted_per_class, strict=True)
        },
        "weighted_confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=label_indices, sample_weight=weights
        ).tolist(),
        "usage": dict(total_usage),
        "estimated_batch_cost_usd": estimated_cost_usd(
            dict(total_usage),
            manifest.get("pricing_usd_per_million_tokens"),
            float(manifest.get("batch_price_multiplier", 0.5)),
        ),
        "quality_gate": {
            "macro_f1_threshold": args.gate_macro_f1,
            "coverage_threshold": args.gate_coverage,
            "passed": gate_passed,
            "decision": (
                "proceed_to_distillation"
                if gate_passed
                else "stop_api_expansion"
            ),
        },
    }
    write_jsonl(args.run_dir / "teacher_annotations.jsonl", annotations)
    write_jsonl(args.run_dir / "score_failures.jsonl", failures)
    write_json(args.run_dir / "metrics.json", metrics)
    with (args.run_dir / "teacher_predictions.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "id",
                "true_action",
                "predicted_action",
                "runner_up",
                "confidence",
            ],
        )
        writer.writeheader()
        writer.writerows(prediction_rows)
    append_ledger(
        args.project_dir,
        "score",
        {
            "run_dir": str(args.run_dir),
            "model": metrics["model"],
            "coverage": coverage,
            "raw_macro_f1": raw_macro,
            "estimated_full_prior_macro_f1": weighted_macro,
            "usage": dict(total_usage),
            "estimated_batch_cost_usd": metrics["estimated_batch_cost_usd"],
            "quality_gate": metrics["quality_gate"],
        },
    )
    print(
        f"teacher_score coverage={coverage:.4f} "
        f"raw_macro_f1={raw_macro:.6f} "
        f"estimated_full_prior_macro_f1={weighted_macro:.6f}"
    )
    print("teacher_validation_per_class_f1:")
    for action, value in zip(ACTIONS, weighted_per_class, strict=True):
        print(f"  {action:18s} {value:.6f}")
    print(
        f"quality_gate={'PASS' if gate_passed else 'FAIL'} "
        f"threshold={args.gate_macro_f1:.3f} "
        f"decision={metrics['quality_gate']['decision']}"
    )


def cleanup(args: argparse.Namespace) -> None:
    """Delete remote Files API objects after local results are downloaded."""
    state = load_batch_state(args.run_dir)
    output_path = args.run_dir / "batch_output.jsonl"
    if not output_path.is_file() or not state.get("local_output_sha256"):
        raise RuntimeError("Download and preserve the Batch output before cleanup")
    if sha256_file(output_path) != state["local_output_sha256"]:
        raise RuntimeError("Local Batch output hash changed; refusing remote cleanup")
    client = openai_client()
    deleted: list[str] = []
    failures: dict[str, str] = {}
    for field in ("input_file_id", "output_file_id", "error_file_id"):
        file_id = state.get(field)
        if not file_id or file_id in deleted:
            continue
        try:
            client.files.delete(file_id)
            deleted.append(file_id)
        except Exception as exc:
            failures[file_id] = f"{type(exc).__name__}: {exc}"
    state["remote_cleanup"] = {
        "at_utc": utc_now(),
        "deleted_file_ids": deleted,
        "failures": failures,
    }
    write_json(args.run_dir / "batch_state.json", state)
    append_ledger(
        args.project_dir,
        "cleanup_remote_files",
        {
            "run_dir": str(args.run_dir),
            "batch_id": state["batch_id"],
            "deleted_file_ids": deleted,
            "failures": failures,
        },
    )
    print(f"remote_files_deleted={deleted} failures={failures}")
    if failures:
        raise RuntimeError("Some remote files could not be deleted")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        choices=(
            "prepare",
            "smoke",
            "submit",
            "status",
            "download",
            "score",
            "cleanup",
        ),
    )
    parser.add_argument("--project-dir", type=Path, default=Path.cwd())
    parser.add_argument("--data-dir", type=Path, default=Path("./data"))
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path("./artifacts/api_teacher_16/pilot_v1"),
    )
    parser.add_argument(
        "--model", default=os.environ.get("API_MODEL_16", DEFAULT_MODEL)
    )
    parser.add_argument(
        "--reasoning-effort",
        choices=("none", "low", "medium", "high"),
        default=os.environ.get("REASONING_EFFORT_16", "low"),
    )
    parser.add_argument("--max-completion-tokens", type=int, default=800)
    parser.add_argument("--input-price-per-million", type=float)
    parser.add_argument("--output-price-per-million", type=float)
    parser.add_argument("--valid-size", type=float, default=0.20)
    parser.add_argument("--per-class", type=int, default=100)
    parser.add_argument("--recent-events", type=int, default=12)
    parser.add_argument("--smoke-count", type=int, default=3)
    parser.add_argument("--gate-macro-f1", type=float, default=0.82)
    parser.add_argument("--gate-coverage", type=float, default=0.98)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    args.project_dir = args.project_dir.resolve()
    args.data_dir = args.data_dir.resolve()
    args.run_dir = args.run_dir.resolve()
    return args


def main() -> None:
    args = parse_args()
    handlers = {
        "prepare": prepare,
        "smoke": smoke,
        "submit": submit,
        "status": status,
        "download": download,
        "score": score,
        "cleanup": cleanup,
    }
    try:
        handlers[args.mode](args)
    except Exception as exc:
        append_ledger(
            args.project_dir,
            f"{args.mode}_error",
            {
                "run_dir": str(args.run_dir),
                "error_type": type(exc).__name__,
                "error": str(exc),
            },
        )
        raise


if __name__ == "__main__":
    main()
