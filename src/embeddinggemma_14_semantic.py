"""Experiment 14: frozen EmbeddingGemma semantic expert for Macro F1.

The expensive encoder is used only to cache a 768-dimensional embedding of
the current prompt.  A small supervised head combines that embedding with
compact session/history features.  This creates an expert that is genuinely
different from the history-heavy mDeBERTa model and is cheap to retrain.

The encoder is always loaded from a local directory.  No Hub/API access is
performed by this file.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import json
import math
import os
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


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
ACTION_TO_LABEL = {action: index for index, action in enumerate(ACTIONS)}
ACTION_GROUPS = ("inspect", "modify", "execute", "decide")
ACTION_TO_GROUP = {
    "read_file": 0,
    "grep_search": 0,
    "list_directory": 0,
    "glob_pattern": 0,
    "edit_file": 1,
    "write_file": 1,
    "apply_patch": 1,
    "run_bash": 2,
    "run_tests": 2,
    "lint_or_typecheck": 2,
    "ask_user": 3,
    "plan_task": 3,
    "web_search": 3,
    "respond_only": 3,
}
LABEL_TO_GROUP = torch.tensor(
    [ACTION_TO_GROUP[action] for action in ACTIONS], dtype=torch.long
)

CLASSIFICATION_PREFIX = "task: classification | query: "
USER_TIERS = ("<other>", "enterprise", "pro", "free")
LANGUAGE_PREFS = ("<other>", "ko", "en", "mixed")
CI_STATUSES = ("<other>", "passed", "failed", "none")
GIT_STATES = ("unknown", "clean", "dirty")
ACTION_STATES = ("<none>",) + ACTIONS
RESULT_STATUSES = ("none", "success", "failed", "other")
PROMPT_LANGUAGES = ("other", "ko", "en", "mixed")

FAILURE_WORDS = (
    "failed",
    "failure",
    "error",
    "exception",
    "traceback",
    "not found",
    "missing",
    "denied",
    "timeout",
    "실패",
    "오류",
    "에러",
)
SUCCESS_WORDS = (
    "success",
    "passed",
    "completed",
    "done",
    "saved",
    "created",
    "updated",
    "완료",
    "성공",
    "저장",
)


def safe_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def safe_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def as_float(value: Any) -> float:
    try:
        result = float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0
    return result if math.isfinite(result) else 0.0


def load_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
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
                raise ValueError(f"{path}:{line_no}: JSONL row must be an object")
            rows.append(row)
            if limit is not None and len(rows) >= limit:
                break
    return rows


def load_labels(path: Path) -> dict[str, str]:
    labels: dict[str, str] = {}
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != ["id", "action"]:
            raise ValueError(f"Unexpected label columns: {reader.fieldnames}")
        for row in reader:
            sample_id = row["id"]
            action = row["action"]
            if sample_id in labels:
                raise ValueError(f"Duplicate label id: {sample_id}")
            if action not in ACTION_TO_LABEL:
                raise ValueError(f"Unknown action: {action}")
            labels[sample_id] = action
    return labels


def current_prompt(sample: dict[str, Any]) -> str:
    value = sample.get("current_prompt", "")
    return value if isinstance(value, str) else str(value or "")


def classification_text(sample: dict[str, Any]) -> str:
    """Use EmbeddingGemma's official classification query instruction."""
    return CLASSIFICATION_PREFIX + current_prompt(sample).strip()


def session_id(sample_id: str) -> str:
    return sample_id.rsplit("-step_", maxsplit=1)[0]


def previous_action_events(sample: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        event
        for event in safe_list(sample.get("history"))
        if isinstance(event, dict) and event.get("role") == "assistant_action"
    ]


def result_status(value: str) -> str:
    lowered = value.lower().strip()
    if not lowered:
        return "none"
    if any(word in lowered for word in FAILURE_WORDS):
        return "failed"
    if any(word in lowered for word in SUCCESS_WORDS):
        return "success"
    return "other"


def prompt_language(value: str) -> str:
    has_korean = any("\uac00" <= character <= "\ud7a3" for character in value)
    has_latin = any(
        ("a" <= character.lower() <= "z") for character in value
    )
    if has_korean and has_latin:
        return "mixed"
    if has_korean:
        return "ko"
    if has_latin:
        return "en"
    return "other"


def collect_code_languages(
    samples: Iterable[dict[str, Any]], max_languages: int
) -> list[str]:
    counts: Counter[str] = Counter()
    for sample in samples:
        meta = safe_dict(sample.get("session_meta"))
        workspace = safe_dict(meta.get("workspace"))
        for language, value in safe_dict(workspace.get("language_mix")).items():
            if isinstance(value, (int, float)):
                counts[str(language)] += 1
    return [name for name, _ in counts.most_common(max_languages)]


def _one_hot(value: str, vocabulary: tuple[str, ...]) -> list[float]:
    fallback = vocabulary[0]
    normalized = value if value in vocabulary else fallback
    index = vocabulary.index(normalized)
    result = [0.0] * len(vocabulary)
    result[index] = 1.0
    return result


def raw_structured_features(
    sample: dict[str, Any], code_languages: list[str]
) -> np.ndarray:
    meta = safe_dict(sample.get("session_meta"))
    workspace = safe_dict(meta.get("workspace"))
    history = [
        event for event in safe_list(sample.get("history")) if isinstance(event, dict)
    ]
    action_events = previous_action_events(sample)
    actions = [str(event.get("name", "")) for event in action_events]
    counts = Counter(actions)
    last_result = (
        str(action_events[-1].get("result_summary", "")) if action_events else ""
    )
    prompt = current_prompt(sample)

    git_dirty = workspace.get("git_dirty")
    git_state = (
        "dirty" if git_dirty is True else "clean" if git_dirty is False else "unknown"
    )
    categorical: list[float] = []
    categorical.extend(_one_hot(str(meta.get("user_tier", "")), USER_TIERS))
    categorical.extend(
        _one_hot(str(meta.get("language_pref", "")), LANGUAGE_PREFS)
    )
    categorical.extend(
        _one_hot(str(workspace.get("last_ci_status", "")), CI_STATUSES)
    )
    categorical.extend(_one_hot(git_state, GIT_STATES))
    categorical.extend(
        _one_hot(actions[-1] if actions else "<none>", ACTION_STATES)
    )
    categorical.extend(
        _one_hot(actions[-2] if len(actions) >= 2 else "<none>", ACTION_STATES)
    )
    categorical.extend(_one_hot(result_status(last_result), RESULT_STATUSES))
    categorical.extend(_one_hot(prompt_language(prompt), PROMPT_LANGUAGES))

    users = [event for event in history if event.get("role") == "user"]
    numeric = [
        math.log1p(max(0.0, as_float(meta.get("turn_index")))),
        math.log1p(max(0.0, as_float(meta.get("budget_tokens_remaining")))),
        math.log1p(max(0.0, as_float(meta.get("elapsed_session_sec")))),
        math.log1p(max(0.0, as_float(workspace.get("loc")))),
        math.log1p(len(safe_list(workspace.get("open_files")))),
        math.log1p(len(history)),
        math.log1p(len(users)),
        math.log1p(len(action_events)),
        math.log1p(len(prompt)),
        math.log1p(len(prompt.split())),
        float(prompt.count("?")),
        float(prompt.count("!")),
    ]
    numeric.extend(math.log1p(counts[action]) for action in ACTIONS)
    language_mix = safe_dict(workspace.get("language_mix"))
    numeric.extend(as_float(language_mix.get(language, 0.0)) for language in code_languages)
    return np.asarray(categorical + numeric, dtype=np.float32)


def build_feature_config(
    samples: list[dict[str, Any]], max_code_languages: int = 24
) -> dict[str, Any]:
    code_languages = collect_code_languages(samples, max_code_languages)
    rows = [raw_structured_features(sample, code_languages) for sample in samples]
    matrix = np.stack(rows)
    categorical_dim = (
        len(USER_TIERS)
        + len(LANGUAGE_PREFS)
        + len(CI_STATUSES)
        + len(GIT_STATES)
        + 2 * len(ACTION_STATES)
        + len(RESULT_STATUSES)
        + len(PROMPT_LANGUAGES)
    )
    numeric = matrix[:, categorical_dim:]
    mean = numeric.mean(axis=0)
    std = numeric.std(axis=0)
    std[std < 1e-6] = 1.0
    return {
        "code_languages": code_languages,
        "categorical_dim": categorical_dim,
        "numeric_mean": mean.tolist(),
        "numeric_std": std.tolist(),
        "structured_dim": int(matrix.shape[1]),
    }


def structured_matrix(
    samples: list[dict[str, Any]], feature_config: dict[str, Any]
) -> np.ndarray:
    code_languages = [str(value) for value in feature_config["code_languages"]]
    categorical_dim = int(feature_config["categorical_dim"])
    matrix = np.stack(
        [raw_structured_features(sample, code_languages) for sample in samples]
    )
    if matrix.shape[1] != int(feature_config["structured_dim"]):
        raise ValueError("Structured feature dimension does not match the artifact")
    mean = np.asarray(feature_config["numeric_mean"], dtype=np.float32)
    std = np.asarray(feature_config["numeric_std"], dtype=np.float32)
    matrix[:, categorical_dim:] = (matrix[:, categorical_dim:] - mean) / std
    return matrix.astype(np.float32, copy=False)


def ids_digest(samples: list[dict[str, Any]]) -> str:
    payload = "\n".join(str(sample.get("id", "")) for sample in samples)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def directory_fingerprint(path: Path) -> str:
    if not path.is_dir():
        raise FileNotFoundError(f"Local encoder directory does not exist: {path}")
    entries = []
    for file in sorted(path.rglob("*")):
        if file.is_file():
            entries.append(f"{file.relative_to(path).as_posix()}:{file.stat().st_size}")
    if not entries:
        raise ValueError(f"Local encoder directory is empty: {path}")
    return hashlib.sha256("\n".join(entries).encode("utf-8")).hexdigest()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def encoder_dtype(device: torch.device, precision: str) -> torch.dtype:
    if precision == "fp16":
        raise ValueError("EmbeddingGemma activations do not support fp16; use bf16 or fp32")
    if precision == "bf16":
        if device.type != "cuda" or not torch.cuda.is_bf16_supported():
            raise RuntimeError("bf16 was requested but this CUDA device does not support it")
        return torch.bfloat16
    if precision == "fp32":
        return torch.float32
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float32


def load_local_encoder(
    model_dir: Path, device: torch.device, precision: str, max_length: int
) -> Any:
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "sentence-transformers is required; install requirements_embeddinggemma.txt"
        ) from exc
    dtype = encoder_dtype(device, precision)
    print(
        f"loading_local_encoder={model_dir} device={device} dtype={dtype} "
        f"max_length={max_length}"
    )
    load_kwargs: dict[str, Any] = {
        "device": str(device),
        "trust_remote_code": False,
        "local_files_only": True,
        "model_kwargs": {"torch_dtype": dtype, "local_files_only": True},
        "config_kwargs": {"local_files_only": True},
    }
    # SentenceTransformers renamed tokenizer_kwargs to processor_kwargs. Keep
    # compatibility with both sides of that API change without a warning.
    if "processor_kwargs" in inspect.signature(SentenceTransformer).parameters:
        load_kwargs["processor_kwargs"] = {"local_files_only": True}
    else:
        load_kwargs["tokenizer_kwargs"] = {"local_files_only": True}
    model = SentenceTransformer(str(model_dir), **load_kwargs)
    model.max_seq_length = max_length
    model.eval()
    return model


@torch.no_grad()
def encode_samples(
    samples: list[dict[str, Any]],
    model_dir: Path,
    batch_size: int,
    precision: str,
    max_length: int,
    chunk_size: int,
) -> torch.Tensor:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_local_encoder(model_dir, device, precision, max_length)
    chunks: list[torch.Tensor] = []
    started = time.monotonic()
    total_chunks = max(1, math.ceil(len(samples) / chunk_size))
    for chunk_index, start in enumerate(range(0, len(samples), chunk_size), start=1):
        selected = samples[start : start + chunk_size]
        texts = [classification_text(sample) for sample in selected]
        # Explicit prompt="" prevents SentenceTransformers from adding a default
        # retrieval prompt on top of our classification instruction.
        encoded = model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_tensor=True,
            normalize_embeddings=True,
            prompt="",
        )
        chunks.append(encoded.detach().to(device="cpu", dtype=torch.float16))
        elapsed = time.monotonic() - started
        eta = elapsed / chunk_index * (total_chunks - chunk_index)
        print(
            f"embedding_chunk={chunk_index}/{total_chunks} rows={min(start+len(selected), len(samples)):,}"
            f"/{len(samples):,} elapsed_min={elapsed/60:.1f} eta_min={eta/60:.1f}"
        )
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if not chunks:
        return torch.empty((0, 768), dtype=torch.float16)
    result = torch.cat(chunks, dim=0).contiguous()
    if result.ndim != 2 or result.shape[0] != len(samples):
        raise RuntimeError(f"Unexpected embedding shape: {tuple(result.shape)}")
    return result


def ensure_embedding_cache(
    samples: list[dict[str, Any]], args: argparse.Namespace
) -> None:
    metadata_path = args.cache_path.with_suffix(".json")
    fingerprint = directory_fingerprint(args.encoder_dir)
    if args.cache_path.is_file() and metadata_path.is_file() and not args.refresh_cache:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        valid = (
            int(metadata.get("rows", -1)) == len(samples)
            and metadata.get("ids_sha256") == ids_digest(samples)
            and metadata.get("encoder_fingerprint") == fingerprint
            and int(metadata.get("max_length", -1)) == args.max_length
            and metadata.get("classification_prefix") == CLASSIFICATION_PREFIX
        )
        if not valid:
            raise ValueError(
                "Existing embedding cache does not match data/model/settings. "
                "Use --refresh-cache or a new --cache-path."
            )
        print(f"embedding_cache_reused={args.cache_path} rows={len(samples):,}")
        return

    embeddings = encode_samples(
        samples,
        args.encoder_dir,
        args.extract_batch_size,
        args.precision,
        args.max_length,
        args.encode_chunk_size,
    )
    args.cache_path.parent.mkdir(parents=True, exist_ok=True)
    save_file({"embeddings": embeddings}, args.cache_path)
    metadata = {
        "rows": len(samples),
        "ids_sha256": ids_digest(samples),
        "embedding_dim": int(embeddings.shape[1]),
        "encoder_fingerprint": fingerprint,
        "classification_prefix": CLASSIFICATION_PREFIX,
        "max_length": args.max_length,
        "storage_dtype": "float16",
    }
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"embedding_cache_saved={args.cache_path} rows={len(samples):,} "
        f"size_mb={args.cache_path.stat().st_size/(1024*1024):.1f}"
    )


class SemanticActionHead(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        structured_dim: int,
        hidden_dim: int = 384,
        structured_hidden_dim: int = 96,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.semantic = nn.Sequential(
            nn.LayerNorm(embedding_dim),
            nn.Linear(embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.structured = nn.Sequential(
            nn.LayerNorm(structured_dim),
            nn.Linear(structured_dim, structured_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        fusion_dim = hidden_dim + structured_hidden_dim
        self.fusion = nn.Sequential(
            nn.LayerNorm(fusion_dim),
            nn.Linear(fusion_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(256, len(ACTIONS))
        self.group_head = nn.Linear(256, len(ACTION_GROUPS))

    def forward(
        self, embeddings: torch.Tensor, structured: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        fused = torch.cat(
            (self.semantic(embeddings), self.structured(structured)), dim=-1
        )
        hidden = self.fusion(fused)
        return {
            "logits": self.classifier(hidden),
            "group_logits": self.group_head(hidden),
        }


def class_weights(labels: torch.Tensor, mode: str) -> torch.Tensor | None:
    if mode == "none":
        return None
    counts = torch.bincount(labels, minlength=len(ACTIONS)).float().clamp_min(1.0)
    if mode == "balanced":
        values = counts.reciprocal()
    elif mode == "sqrt_balanced":
        values = counts.rsqrt()
    else:
        raise ValueError(f"Unknown class-weight mode: {mode}")
    return values / values.mean()


def focal_cross_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    weights: torch.Tensor | None,
    gamma: float,
    label_smoothing: float,
) -> torch.Tensor:
    losses = nn.functional.cross_entropy(
        logits, labels, reduction="none", label_smoothing=label_smoothing
    )
    probability = torch.softmax(logits, dim=-1).gather(1, labels[:, None]).squeeze(1)
    losses = losses * (1.0 - probability).pow(gamma)
    if weights is None:
        return losses.mean()
    sample_weights = weights[labels]
    return (losses * sample_weights).sum() / sample_weights.sum().clamp_min(1e-8)


def macro_f1(logits: np.ndarray, labels: np.ndarray, bias: np.ndarray) -> float:
    predictions = (logits + bias[None, :]).argmax(axis=1)
    return float(
        f1_score(
            labels,
            predictions,
            labels=np.arange(len(ACTIONS)),
            average="macro",
            zero_division=0,
        )
    )


def optimize_bias(
    logits: np.ndarray, labels: np.ndarray, rounds: int, max_abs: float, step: float
) -> tuple[np.ndarray, float]:
    bias = np.zeros(len(ACTIONS), dtype=np.float32)
    best = macro_f1(logits, labels, bias)
    candidates = np.arange(-max_abs, max_abs + 0.5 * step, step, dtype=np.float32)
    for _ in range(rounds):
        changed = False
        for class_index in range(len(ACTIONS)):
            original = float(bias[class_index])
            best_value = original
            for value in candidates:
                bias[class_index] = value
                score = macro_f1(logits, labels, bias)
                if score > best + 1e-12:
                    best = score
                    best_value = float(value)
            bias[class_index] = best_value
            changed |= best_value != original
        if not changed:
            break
    bias -= bias.mean()
    return bias, macro_f1(logits, labels, bias)


def make_loader(
    embeddings: torch.Tensor,
    structured: torch.Tensor,
    labels: torch.Tensor,
    indices: np.ndarray,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    index = torch.as_tensor(indices, dtype=torch.long)
    dataset = TensorDataset(embeddings[index], structured[index], labels[index])
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0)


@torch.no_grad()
def collect_logits(
    model: SemanticActionHead, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    for embedding_batch, structured_batch, label_batch in loader:
        output = model(
            embedding_batch.to(device=device, dtype=torch.float32),
            structured_batch.to(device=device, dtype=torch.float32),
        )
        logits.append(output["logits"].cpu().numpy())
        labels.append(label_batch.numpy())
    return np.concatenate(logits), np.concatenate(labels)


def train_head(
    embeddings: torch.Tensor,
    structured: torch.Tensor,
    labels: torch.Tensor,
    train_indices: np.ndarray,
    valid_indices: np.ndarray | None,
    epochs: int,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], np.ndarray, int, float]:
    set_seed(args.seed)
    model = SemanticActionHead(
        int(embeddings.shape[1]),
        int(structured.shape[1]),
        args.hidden_dim,
        args.structured_hidden_dim,
        args.dropout,
    ).to(device)
    train_loader = make_loader(
        embeddings,
        structured,
        labels,
        train_indices,
        args.head_batch_size,
        True,
    )
    valid_loader = (
        make_loader(
            embeddings,
            structured,
            labels,
            valid_indices,
            args.eval_batch_size,
            False,
        )
        if valid_indices is not None
        else None
    )
    selected_labels = labels[torch.as_tensor(train_indices)]
    weights = class_weights(selected_labels, args.class_weight)
    if weights is not None:
        weights = weights.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.head_lr, weight_decay=args.weight_decay
    )
    # During full-data refit, `epochs` is the validation-selected best epoch.
    # Preserve the original validation LR trajectory instead of compressing the
    # complete cosine schedule into fewer epochs.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs)
    )
    best_score = -1.0
    best_epoch = epochs
    best_bias = np.zeros(len(ACTIONS), dtype=np.float32)
    best_state: dict[str, torch.Tensor] | None = None
    stale_epochs = 0
    started = time.monotonic()

    for epoch in range(1, epochs + 1):
        model.train()
        loss_total = 0.0
        action_total = 0.0
        group_total = 0.0
        for embedding_batch, structured_batch, label_batch in train_loader:
            embedding_batch = embedding_batch.to(device=device, dtype=torch.float32)
            structured_batch = structured_batch.to(device=device, dtype=torch.float32)
            label_batch = label_batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            output = model(embedding_batch, structured_batch)
            action_loss = focal_cross_entropy(
                output["logits"],
                label_batch,
                weights,
                args.focal_gamma,
                args.label_smoothing,
            )
            group_loss = nn.functional.cross_entropy(
                output["group_logits"], LABEL_TO_GROUP.to(device)[label_batch]
            )
            loss = action_loss + args.group_loss_weight * group_loss
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            loss_total += float(loss.detach())
            action_total += float(action_loss.detach())
            group_total += float(group_loss.detach())
        scheduler.step()

        count = max(1, len(train_loader))
        elapsed = (time.monotonic() - started) / 60
        message = (
            f"epoch={epoch}/{epochs} loss={loss_total/count:.5f} "
            f"action={action_total/count:.5f} group={group_total/count:.5f} "
            f"lr={scheduler.get_last_lr()[0]:.3e} elapsed_min={elapsed:.1f}"
        )
        if valid_loader is None:
            print(message)
            continue

        validation_logits, validation_labels = collect_logits(
            model, valid_loader, device
        )
        zero_bias = np.zeros(len(ACTIONS), dtype=np.float32)
        raw_score = macro_f1(validation_logits, validation_labels, zero_bias)
        bias, calibrated_score = optimize_bias(
            validation_logits,
            validation_labels,
            args.calibration_rounds,
            args.calibration_max_abs,
            args.calibration_step,
        )
        predictions = (validation_logits + bias[None, :]).argmax(axis=1)
        accuracy = accuracy_score(validation_labels, predictions)
        print(
            message
            + f" raw_macro_f1={raw_score:.6f}"
            + f" calibrated_macro_f1={calibrated_score:.6f}"
            + f" accuracy={accuracy:.6f}"
        )
        if calibrated_score > best_score + args.min_delta:
            best_score = calibrated_score
            best_epoch = epoch
            best_bias = bias.copy()
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                print(f"early_stopping epoch={epoch} best_epoch={best_epoch}")
                break

    if best_state is None:
        best_state = {
            name: value.detach().cpu().clone()
            for name, value in model.state_dict().items()
        }
        best_score = float("nan")
    return best_state, best_bias, best_epoch, best_score


def print_validation_report(
    state: dict[str, torch.Tensor],
    embeddings: torch.Tensor,
    structured: torch.Tensor,
    labels: torch.Tensor,
    valid_indices: np.ndarray,
    bias: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
) -> None:
    model = SemanticActionHead(
        int(embeddings.shape[1]),
        int(structured.shape[1]),
        args.hidden_dim,
        args.structured_hidden_dim,
        args.dropout,
    ).to(device)
    model.load_state_dict(state, strict=True)
    loader = make_loader(
        embeddings,
        structured,
        labels,
        valid_indices,
        args.eval_batch_size,
        False,
    )
    logits, expected = collect_logits(model, loader, device)
    predicted = (logits + bias[None, :]).argmax(axis=1)
    scores = f1_score(
        expected,
        predicted,
        labels=np.arange(len(ACTIONS)),
        average=None,
        zero_division=0,
    )
    print("validation_per_class_f1:")
    for action, score in zip(ACTIONS, scores, strict=True):
        print(f"  {action:18s} {score:.6f}")


def save_head(
    output_dir: Path,
    state: dict[str, torch.Tensor],
    feature_config: dict[str, Any],
    embedding_dim: int,
    bias: np.ndarray,
    best_epoch: int,
    validation_macro_f1: float,
    trained_on_full: bool,
    args: argparse.Namespace,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    save_file(
        {name: value.contiguous() for name, value in state.items()},
        output_dir / "head.safetensors",
    )
    config = {
        "experiment": "14_embeddinggemma_semantic_expert",
        "actions": list(ACTIONS),
        "embedding_dim": embedding_dim,
        "feature_config": feature_config,
        "hidden_dim": args.hidden_dim,
        "structured_hidden_dim": args.structured_hidden_dim,
        "dropout": args.dropout,
        "class_bias": bias.tolist(),
        "best_epoch": best_epoch,
        "validation_macro_f1": validation_macro_f1,
        "trained_on_full": trained_on_full,
        "classification_prefix": CLASSIFICATION_PREFIX,
        "max_length": args.max_length,
        "encoder_precision": args.precision,
    }
    (output_dir / "semantic_head_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"semantic_head_saved={output_dir} best_epoch={best_epoch} "
        f"validation_macro_f1={validation_macro_f1:.6f}"
    )


def load_head(
    head_dir: Path, device: torch.device
) -> tuple[SemanticActionHead, dict[str, Any]]:
    config = json.loads(
        (head_dir / "semantic_head_config.json").read_text(encoding="utf-8")
    )
    if tuple(config["actions"]) != ACTIONS:
        raise ValueError("Action order in semantic head artifact is incompatible")
    model = SemanticActionHead(
        int(config["embedding_dim"]),
        int(config["feature_config"]["structured_dim"]),
        int(config["hidden_dim"]),
        int(config["structured_hidden_dim"]),
        float(config["dropout"]),
    )
    model.load_state_dict(
        load_file(head_dir / "head.safetensors", device="cpu"), strict=True
    )
    return model.to(device).eval(), config


@torch.no_grad()
def predict_probabilities(
    samples: list[dict[str, Any]],
    encoder_dir: Path,
    head_dir: Path,
    extract_batch_size: int = 32,
    head_batch_size: int = 2048,
    precision: str = "auto",
) -> np.ndarray:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    head, config = load_head(head_dir, device)
    embeddings = encode_samples(
        samples,
        encoder_dir,
        extract_batch_size,
        precision,
        int(config["max_length"]),
        chunk_size=8192,
    )
    structured = torch.from_numpy(
        structured_matrix(samples, config["feature_config"])
    )
    dummy_labels = torch.zeros(len(samples), dtype=torch.long)
    loader = make_loader(
        embeddings,
        structured,
        dummy_labels,
        np.arange(len(samples)),
        head_batch_size,
        False,
    )
    bias = torch.tensor(config["class_bias"], device=device, dtype=torch.float32)
    rows: list[np.ndarray] = []
    for embedding_batch, structured_batch, _ in loader:
        output = head(
            embedding_batch.to(device=device, dtype=torch.float32),
            structured_batch.to(device=device, dtype=torch.float32),
        )
        rows.append(torch.softmax(output["logits"] + bias, dim=-1).cpu().numpy())
    del head
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return np.concatenate(rows).astype(np.float32, copy=False)


def write_submission(
    data_dir: Path,
    encoder_dir: Path,
    head_dir: Path,
    output_path: Path,
    extract_batch_size: int,
    head_batch_size: int,
    precision: str,
) -> None:
    samples = load_jsonl(data_dir / "test.jsonl")
    probabilities = predict_probabilities(
        samples,
        encoder_dir,
        head_dir,
        extract_batch_size,
        head_batch_size,
        precision,
    )
    predictions = [ACTIONS[index] for index in probabilities.argmax(axis=1)]
    prediction_map = {
        str(sample.get("id", "")): prediction
        for sample, prediction in zip(samples, predictions, strict=True)
    }
    with (data_dir / "sample_submission.csv").open(
        newline="", encoding="utf-8-sig"
    ) as file:
        rows = list(csv.DictReader(file))
    if set(prediction_map) != {row["id"] for row in rows}:
        raise ValueError("test.jsonl and sample_submission.csv ids do not match")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["id", "action"])
        writer.writeheader()
        for row in rows:
            writer.writerow({"id": row["id"], "action": prediction_map[row["id"]]})
    print(f"submission_saved={output_path} rows={len(rows):,}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=("cache", "validate", "train-full", "predict"), default="train-full"
    )
    parser.add_argument("--data-dir", type=Path, default=Path("./data"))
    parser.add_argument("--encoder-dir", type=Path, required=True)
    parser.add_argument(
        "--cache-path",
        type=Path,
        default=Path("./artifacts/embeddinggemma_14_train.safetensors"),
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("./artifacts/embeddinggemma_14")
    )
    parser.add_argument(
        "--submission-out", type=Path, default=Path("./output/embeddinggemma_14.csv")
    )
    parser.add_argument("--refresh-cache", action="store_true")
    parser.add_argument("--extract-batch-size", type=int, default=32)
    parser.add_argument("--encode-chunk-size", type=int, default=8192)
    parser.add_argument("--head-batch-size", type=int, default=1024)
    parser.add_argument("--eval-batch-size", type=int, default=2048)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--precision", choices=("auto", "bf16", "fp32", "fp16"), default="auto")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--head-lr", type=float, default=8e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--hidden-dim", type=int, default=384)
    parser.add_argument("--structured-hidden-dim", type=int, default=96)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument(
        "--class-weight",
        choices=("none", "balanced", "sqrt_balanced"),
        default="sqrt_balanced",
    )
    parser.add_argument("--focal-gamma", type=float, default=1.0)
    parser.add_argument("--label-smoothing", type=float, default=0.02)
    parser.add_argument("--group-loss-weight", type=float, default=0.1)
    parser.add_argument("--valid-size", type=float, default=0.2)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--calibration-rounds", type=int, default=2)
    parser.add_argument("--calibration-max-abs", type=float, default=0.6)
    parser.add_argument("--calibration-step", type=float, default=0.1)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--max-code-languages", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.extract_batch_size < 1 or args.encode_chunk_size < 1:
        raise ValueError("Batch and chunk sizes must be positive")
    set_seed(args.seed)
    if args.mode == "predict":
        write_submission(
            args.data_dir,
            args.encoder_dir,
            args.output_dir,
            args.submission_out,
            args.extract_batch_size,
            args.eval_batch_size,
            args.precision,
        )
        return

    samples = load_jsonl(args.data_dir / "train.jsonl", limit=args.limit)
    label_map = load_labels(args.data_dir / "train_labels.csv")
    sample_ids = [str(sample.get("id", "")) for sample in samples]
    if any(not sample_id for sample_id in sample_ids):
        raise ValueError("Every training sample must have a non-empty id")
    missing = [sample_id for sample_id in sample_ids if sample_id not in label_map]
    if missing:
        raise ValueError(f"Missing labels for {len(missing)} samples")
    labels_np = np.asarray(
        [ACTION_TO_LABEL[label_map[sample_id]] for sample_id in sample_ids],
        dtype=np.int64,
    )
    ensure_embedding_cache(samples, args)
    if args.mode == "cache":
        return

    cached = load_file(args.cache_path, device="cpu")
    embeddings = cached["embeddings"]
    if len(embeddings) != len(samples):
        raise ValueError("Embedding cache row count mismatch")
    feature_config = build_feature_config(samples, args.max_code_languages)
    structured = torch.from_numpy(structured_matrix(samples, feature_config))
    labels = torch.from_numpy(labels_np)
    groups = np.asarray([session_id(sample_id) for sample_id in sample_ids])
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=args.valid_size, random_state=args.seed
    )
    train_indices, valid_indices = next(
        splitter.split(labels_np, labels_np, groups=groups)
    )
    print(
        f"split=train:{len(train_indices):,} valid:{len(valid_indices):,} "
        f"sessions={len(set(groups)):,} embedding_dim={embeddings.shape[1]} "
        f"structured_dim={structured.shape[1]}"
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    validation_state, bias, best_epoch, best_score = train_head(
        embeddings,
        structured,
        labels,
        train_indices,
        valid_indices,
        args.epochs,
        args,
        device,
    )
    print_validation_report(
        validation_state,
        embeddings,
        structured,
        labels,
        valid_indices,
        bias,
        args,
        device,
    )
    if args.mode == "validate":
        save_head(
            args.output_dir,
            validation_state,
            feature_config,
            int(embeddings.shape[1]),
            bias,
            best_epoch,
            best_score,
            False,
            args,
        )
        return

    print(f"refit_full epochs={best_epoch} rows={len(labels):,}")
    full_state, _, _, _ = train_head(
        embeddings,
        structured,
        labels,
        np.arange(len(labels)),
        None,
        best_epoch,
        args,
        device,
    )
    save_head(
        args.output_dir,
        full_state,
        feature_config,
        int(embeddings.shape[1]),
        bias,
        best_epoch,
        best_score,
        True,
        args,
    )


if __name__ == "__main__":
    main()
