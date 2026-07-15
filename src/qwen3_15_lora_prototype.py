"""Experiment 15: Qwen3-Embedding-0.6B LoRA action classifier.

This is a replacement for the saturated mDeBERTa ensemble, not another
frozen-embedding expert. Qwen reads the current prompt, recent tool history,
result summaries, and compact workspace state as one instruction-aware
sequence. LoRA adapts only the last Transformer blocks. A structured metadata
branch and action-description prototypes regularize the 14-way classifier for
Macro F1.

The base model is always loaded from a local directory. Validation training
and full-data refit are separate so the expensive validation run is not
repeated.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

from embeddinggemma_14_semantic import (
    ACTIONS,
    ACTION_GROUPS,
    ACTION_TO_LABEL,
    LABEL_TO_GROUP,
    build_feature_config,
    current_prompt,
    load_jsonl,
    load_labels,
    macro_f1,
    optimize_bias,
    safe_dict,
    safe_list,
    session_id,
    structured_matrix,
)


ACTION_DESCRIPTIONS = {
    "read_file": "inspect the contents of a known file",
    "grep_search": "search inside files for a text or regular-expression pattern",
    "list_directory": "inspect the direct contents of a directory",
    "glob_pattern": "find files whose paths match a wildcard pattern",
    "edit_file": "modify an existing file directly",
    "write_file": "create a new file or replace a file with complete content",
    "apply_patch": "apply a structured diff patch to one or more files",
    "run_bash": "execute a general shell command",
    "run_tests": "run the project's test suite or targeted tests",
    "lint_or_typecheck": "run a linter, formatter check, or static type checker",
    "ask_user": "ask the user for required clarification before continuing",
    "plan_task": "create or update a multi-step work plan",
    "web_search": "search the internet for current or external information",
    "respond_only": "answer the user without invoking another tool",
}

TASK_INSTRUCTION = (
    "Predict the coding agent's single next action from exactly these labels: "
    + ", ".join(ACTIONS)
    + ". Use the current request, completed tool history, and workspace state. "
    "Do not predict a future result; predict only the immediate next action."
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def serialize_context(sample: dict[str, Any], recent_events: int) -> str:
    """Serialize only information available at the prediction point.

    History is chronological and the current prompt is deliberately last, so
    left truncation preserves the most recent decision signal.
    """
    meta = safe_dict(sample.get("session_meta"))
    workspace = safe_dict(meta.get("workspace"))
    language_mix = safe_dict(workspace.get("language_mix"))
    session_line = (
        f"tier={meta.get('user_tier', 'unknown')} "
        f"language_pref={meta.get('language_pref', 'unknown')} "
        f"turn={meta.get('turn_index', 0)} "
        f"budget={meta.get('budget_tokens_remaining', 0)} "
        f"elapsed_sec={meta.get('elapsed_session_sec', 0)}"
    )
    workspace_line = (
        f"languages={json.dumps(language_mix, ensure_ascii=False, sort_keys=True)} "
        f"loc={workspace.get('loc', 0)} git_dirty={workspace.get('git_dirty', 'unknown')} "
        f"ci={workspace.get('last_ci_status', 'none')} "
        f"open_files={json.dumps(safe_list(workspace.get('open_files'))[-8:], ensure_ascii=False)}"
    )
    parts = [
        f"Instruct: {TASK_INSTRUCTION}",
        "Query:",
        f"[SESSION] {session_line}",
        f"[WORKSPACE] {workspace_line}",
        "[HISTORY]",
    ]
    for event in safe_list(sample.get("history"))[-recent_events:]:
        if not isinstance(event, dict):
            continue
        if event.get("role") == "user":
            parts.append(f"USER: {str(event.get('content', ''))[:800]}")
        elif event.get("role") == "assistant_action":
            name = str(event.get("name", "unknown"))
            arguments = json.dumps(
                event.get("args", {}), ensure_ascii=False, sort_keys=True
            )[:500]
            result = str(event.get("result_summary", ""))[:600]
            parts.append(f"ACTION: {name} ARGS: {arguments} RESULT: {result}")
    parts.append(f"[CURRENT_USER_REQUEST] {current_prompt(sample)}")
    return "\n".join(parts)


def label_description_texts() -> list[str]:
    instruction = "Represent a coding-agent tool action and its operational meaning."
    return [
        f"Instruct: {instruction}\nQuery: {action}: {ACTION_DESCRIPTIONS[action]}"
        for action in ACTIONS
    ]


def last_token_pool(
    hidden_states: torch.Tensor, attention_mask: torch.Tensor
) -> torch.Tensor:
    if bool((attention_mask[:, -1] == 1).all()):
        return hidden_states[:, -1]
    lengths = attention_mask.sum(dim=1) - 1
    return hidden_states[
        torch.arange(hidden_states.shape[0], device=hidden_states.device), lengths
    ]


class ContextDataset(Dataset):
    def __init__(
        self,
        texts: list[str],
        structured: torch.Tensor,
        labels: torch.Tensor,
        indices: np.ndarray,
    ) -> None:
        self.texts = texts
        self.structured = structured
        self.labels = labels
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> tuple[str, torch.Tensor, torch.Tensor]:
        selected = int(self.indices[index])
        return self.texts[selected], self.structured[selected], self.labels[selected]


def make_collate(tokenizer: Any, max_length: int) -> Callable[[list[Any]], dict[str, Any]]:
    def collate(rows: list[Any]) -> dict[str, Any]:
        texts, structured, labels = zip(*rows, strict=True)
        tokens = tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=max_length,
            add_special_tokens=True,
            return_tensors="pt",
        )
        return {
            "input_ids": tokens["input_ids"],
            "attention_mask": tokens["attention_mask"],
            "structured": torch.stack(structured),
            "labels": torch.stack(labels),
        }

    return collate


class PrototypeActionHead(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        structured_dim: int,
        prototype_init: torch.Tensor,
        structured_hidden: int = 128,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        if tuple(prototype_init.shape) != (len(ACTIONS), hidden_size):
            raise ValueError(f"Unexpected prototype shape: {tuple(prototype_init.shape)}")
        self.semantic_norm = nn.LayerNorm(hidden_size)
        self.structured = nn.Sequential(
            nn.LayerNorm(structured_dim),
            nn.Linear(structured_dim, structured_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(structured_hidden, hidden_size),
        )
        self.structured_gate_logit = nn.Parameter(torch.tensor(-2.0))
        self.fusion = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Dropout(dropout),
        )
        self.global_classifier = nn.Linear(hidden_size, len(ACTIONS))
        self.group_classifier = nn.Linear(hidden_size, len(ACTION_GROUPS))
        self.action_prototypes = nn.Parameter(prototype_init.float().clone())
        self.prototype_log_scale = nn.Parameter(torch.tensor(math.log(10.0)))
        self.prototype_gate_logit = nn.Parameter(torch.tensor(-0.5))

    def forward(
        self, pooled: torch.Tensor, structured: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        semantic = self.semantic_norm(pooled.float())
        structured_delta = self.structured(structured.float())
        structured_gate = torch.sigmoid(self.structured_gate_logit)
        hidden = self.fusion(semantic + structured_gate * structured_delta)
        normalized_hidden = nn.functional.normalize(hidden, p=2, dim=-1)
        normalized_prototypes = nn.functional.normalize(
            self.action_prototypes, p=2, dim=-1
        )
        prototype_scale = self.prototype_log_scale.clamp(
            math.log(2.0), math.log(50.0)
        ).exp()
        prototype_logits = prototype_scale * (
            normalized_hidden @ normalized_prototypes.transpose(0, 1)
        )
        global_logits = self.global_classifier(hidden)
        prototype_gate = torch.sigmoid(self.prototype_gate_logit)
        return {
            "logits": global_logits + prototype_gate * prototype_logits,
            "global_logits": global_logits,
            "prototype_logits": prototype_logits,
            "group_logits": self.group_classifier(hidden),
            "structured_gate": structured_gate,
            "prototype_gate": prototype_gate,
        }


class QwenActionModel(nn.Module):
    def __init__(self, encoder: nn.Module, head: PrototypeActionHead) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = head

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        structured: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        output = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
            use_cache=False,
        )
        pooled = last_token_pool(output.last_hidden_state, attention_mask)
        return self.head(pooled, structured)


def model_dtype(device: torch.device, precision: str) -> torch.dtype:
    if device.type != "cuda":
        return torch.float32
    if precision == "bf16":
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("bf16 is not supported by this CUDA device")
        return torch.bfloat16
    if precision in ("auto", "fp16"):
        return torch.float16
    return torch.float32


def align_base_state_dict(
    model: nn.Module, state: dict[str, torch.Tensor]
) -> tuple[dict[str, torch.Tensor], list[str]]:
    """Align CausalLM checkpoint prefixes with AutoModel base keys."""
    expected = set(model.state_dict())
    aligned: dict[str, torch.Tensor] = {}
    for key in expected:
        if key in state:
            aligned[key] = state[key]
        elif "model." + key in state:
            aligned[key] = state["model." + key]
        elif "base_model.model." + key in state:
            aligned[key] = state["base_model.model." + key]
    return aligned, sorted(expected - set(aligned))


def load_base_encoder(
    base_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
    for_training: bool,
) -> nn.Module:
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    compact_path = base_dir / "model_int8.safetensors"
    common = {
        "local_files_only": True,
        "trust_remote_code": False,
        "attn_implementation": "sdpa",
    }
    if compact_path.is_file():
        from weight_archive_int8 import load_int8_state

        print(f"loading_compact_qwen_checkpoint={compact_path}")
        config = AutoConfig.from_pretrained(base_dir, local_files_only=True)
        encoder = AutoModel.from_config(
            config,
            trust_remote_code=False,
            attn_implementation="sdpa",
            dtype=dtype,
        )
        packed_state = load_int8_state(compact_path, dtype=dtype)
        aligned, missing = align_base_state_dict(encoder, packed_state)
        if missing:
            raise RuntimeError(
                f"Compact Qwen checkpoint is missing {len(missing)} tensors; first={missing[0]}"
            )
        load_result = encoder.load_state_dict(aligned, strict=False)
        if load_result.missing_keys:
            raise RuntimeError(f"Failed to restore compact Qwen: {load_result.missing_keys[:3]}")
        del packed_state, aligned
    else:
        encoder = AutoModel.from_pretrained(
            base_dir,
            dtype=dtype,
            low_cpu_mem_usage=True,
            **common,
        )
    encoder.config.use_cache = False
    encoder.to(device)
    if for_training:
        encoder.train()
    else:
        encoder.eval()
    return encoder


@torch.no_grad()
def initialize_prototypes(
    encoder: nn.Module,
    tokenizer: Any,
    device: torch.device,
) -> torch.Tensor:
    was_training = encoder.training
    encoder.eval()
    batch = tokenizer(
        label_description_texts(),
        padding=True,
        truncation=True,
        max_length=128,
        add_special_tokens=True,
        return_tensors="pt",
    )
    batch = {name: value.to(device) for name, value in batch.items()}
    output = encoder(**batch, return_dict=True, use_cache=False)
    prototypes = last_token_pool(
        output.last_hidden_state, batch["attention_mask"]
    ).float()
    prototypes = nn.functional.normalize(prototypes, p=2, dim=-1).cpu()
    if was_training:
        encoder.train()
    return prototypes


LORA_LEAF_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def find_lora_target_modules(
    encoder: nn.Module, selected_layers: list[int]
) -> list[str]:
    """Return exact Qwen module paths, independent of PEFT layer regexes.

    ``AutoModel(Qwen3)`` exposes paths beginning with ``layers.0`` whereas a
    causal-LM wrapper exposes ``model.layers.0``.  Some PEFT releases only
    match the latter when ``layers_pattern`` is used.  Discovering concrete
    linear-module paths avoids that version-dependent prefix assumption.
    """
    selected = set(selected_layers)
    targets: list[str] = []
    found_by_layer = {layer: set() for layer in selected_layers}
    for module_name, module in encoder.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        parts = module_name.split(".")
        if not parts or parts[-1] not in LORA_LEAF_MODULES:
            continue
        layer_index: int | None = None
        for position, part in enumerate(parts[:-1]):
            if part == "layers" and position + 1 < len(parts):
                try:
                    layer_index = int(parts[position + 1])
                except ValueError:
                    pass
                break
        if layer_index not in selected:
            continue
        targets.append(module_name)
        found_by_layer[layer_index].add(parts[-1])

    incomplete = {
        layer: sorted(set(LORA_LEAF_MODULES) - leaves)
        for layer, leaves in found_by_layer.items()
        if set(LORA_LEAF_MODULES) - leaves
    }
    if incomplete:
        preview = list(encoder.named_modules())[:8]
        raise RuntimeError(
            "Could not discover all Qwen LoRA modules. "
            f"missing_by_layer={incomplete} module_prefixes={[name for name, _ in preview]}"
        )
    return sorted(targets)


def attach_lora(encoder: nn.Module, args: argparse.Namespace) -> nn.Module:
    try:
        from peft import LoraConfig, TaskType, get_peft_model
    except ImportError as exc:
        raise RuntimeError("peft is required; install requirements_qwen3.txt") from exc
    total_layers = int(encoder.config.num_hidden_layers)
    train_layers = min(args.lora_last_layers, total_layers)
    if train_layers <= 0:
        raise ValueError("--lora-last-layers must be at least 1")
    selected_layers = list(range(total_layers - train_layers, total_layers))
    target_modules = find_lora_target_modules(encoder, selected_layers)
    config = LoraConfig(
        task_type=TaskType.FEATURE_EXTRACTION,
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        target_modules=target_modules,
    )
    model = get_peft_model(encoder, config)
    if args.gradient_checkpointing:
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    total = sum(parameter.numel() for parameter in model.parameters())
    print(
        f"lora_layers={selected_layers[0]}..{selected_layers[-1]} "
        f"targets={len(target_modules)} rank={args.lora_rank} "
        f"trainable={trainable:,}/{total:,} "
        f"({100*trainable/total:.3f}%)"
    )
    return model


def load_tokenizer(base_dir: Path) -> Any:
    tokenizer = AutoTokenizer.from_pretrained(
        base_dir, local_files_only=True, trust_remote_code=False, use_fast=True
    )
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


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
    smoothing: float,
) -> torch.Tensor:
    losses = nn.functional.cross_entropy(
        logits, labels, reduction="none", label_smoothing=smoothing
    )
    probability = torch.softmax(logits, dim=-1).gather(1, labels[:, None]).squeeze(1)
    losses = losses * (1.0 - probability).pow(gamma)
    if weights is None:
        return losses.mean()
    sample_weights = weights[labels]
    return (losses * sample_weights).sum() / sample_weights.sum().clamp_min(1e-8)


def compute_loss(
    output: dict[str, torch.Tensor],
    labels: torch.Tensor,
    weights: torch.Tensor | None,
    args: argparse.Namespace,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    action = focal_cross_entropy(
        output["logits"],
        labels,
        weights,
        args.focal_gamma,
        args.label_smoothing,
    )
    prototype = nn.functional.cross_entropy(
        output["prototype_logits"],
        labels,
        weight=weights,
        label_smoothing=args.label_smoothing,
    )
    group = nn.functional.cross_entropy(
        output["group_logits"], LABEL_TO_GROUP.to(labels.device)[labels]
    )
    total = (
        action
        + args.prototype_loss_weight * prototype
        + args.group_loss_weight * group
    )
    return total, {"action": action, "prototype": prototype, "group": group}


def make_loader(
    texts: list[str],
    structured: torch.Tensor,
    labels: torch.Tensor,
    indices: np.ndarray,
    tokenizer: Any,
    max_length: int,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool,
) -> DataLoader:
    return DataLoader(
        ContextDataset(texts, structured, labels, indices),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=make_collate(tokenizer, max_length),
    )


def autocast_context(device: torch.device, dtype: torch.dtype) -> Any:
    if device.type != "cuda" or dtype == torch.float32:
        return contextlib.nullcontext()
    return torch.autocast(device_type="cuda", dtype=dtype)


def move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, torch.Tensor]:
    return {
        name: value.to(device, non_blocking=True)
        for name, value in batch.items()
        if isinstance(value, torch.Tensor)
    }


@torch.no_grad()
def collect_logits(
    model: QwenActionModel,
    loader: DataLoader,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    for batch in loader:
        batch = move_batch(batch, device)
        with autocast_context(device, dtype):
            output = model(
                batch["input_ids"], batch["attention_mask"], batch["structured"]
            )
        logits.append(output["logits"].float().cpu().numpy())
        labels.append(batch["labels"].cpu().numpy())
    return np.concatenate(logits), np.concatenate(labels)


def capture_adapter_state(encoder: nn.Module) -> dict[str, torch.Tensor]:
    from peft import get_peft_model_state_dict

    return {
        name: value.detach().cpu().clone()
        for name, value in get_peft_model_state_dict(encoder).items()
    }


def restore_adapter_state(encoder: nn.Module, state: dict[str, torch.Tensor]) -> None:
    from peft import set_peft_model_state_dict

    set_peft_model_state_dict(encoder, state)


def print_per_class(labels: np.ndarray, predictions: np.ndarray) -> None:
    values = f1_score(
        labels,
        predictions,
        labels=np.arange(len(ACTIONS)),
        average=None,
        zero_division=0,
    )
    print("validation_per_class_f1:")
    for action, score in zip(ACTIONS, values, strict=True):
        print(f"  {action:18s} {score:.6f}")


def train_model(
    model: QwenActionModel,
    train_loader: DataLoader,
    valid_loader: DataLoader | None,
    train_labels: torch.Tensor,
    run_epochs: int,
    schedule_epochs: int,
    args: argparse.Namespace,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[
    dict[str, torch.Tensor],
    dict[str, torch.Tensor],
    np.ndarray,
    int,
    float,
]:
    weights = class_weights(train_labels, args.class_weight)
    if weights is not None:
        weights = weights.to(device)
    encoder_parameters = [
        parameter for parameter in model.encoder.parameters() if parameter.requires_grad
    ]
    head_parameters = list(model.head.parameters())
    optimizer = torch.optim.AdamW(
        [
            {"params": encoder_parameters, "lr": args.encoder_lr},
            {"params": head_parameters, "lr": args.head_lr},
        ],
        weight_decay=args.weight_decay,
    )
    updates_per_epoch = math.ceil(len(train_loader) / args.grad_accumulation)
    total_updates = max(1, updates_per_epoch * schedule_epochs)
    warmup_steps = int(total_updates * args.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_updates,
    )
    scaler = torch.amp.GradScaler(
        "cuda", enabled=device.type == "cuda" and dtype == torch.float16
    )
    best_score = -1.0
    best_epoch = run_epochs
    best_bias = np.zeros(len(ACTIONS), dtype=np.float32)
    best_adapter: dict[str, torch.Tensor] | None = None
    best_head: dict[str, torch.Tensor] | None = None
    stale_epochs = 0
    update_step = 0
    started = time.monotonic()
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(1, run_epochs + 1):
        model.train()
        totals = {name: 0.0 for name in ("loss", "action", "prototype", "group")}
        window_loss = 0.0
        window_batches = 0
        for micro_step, batch in enumerate(train_loader, start=1):
            batch = move_batch(batch, device)
            with autocast_context(device, dtype):
                output = model(
                    batch["input_ids"],
                    batch["attention_mask"],
                    batch["structured"],
                )
                loss, parts = compute_loss(output, batch["labels"], weights, args)
                scaled_loss = loss / args.grad_accumulation
            scaler.scale(scaled_loss).backward()
            totals["loss"] += float(loss.detach())
            window_loss += float(loss.detach())
            window_batches += 1
            for name, value in parts.items():
                totals[name] += float(value.detach())

            should_update = (
                micro_step % args.grad_accumulation == 0
                or micro_step == len(train_loader)
            )
            if not should_update:
                continue
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(
                [*encoder_parameters, *head_parameters], args.max_grad_norm
            )
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            update_step += 1
            if update_step % args.log_steps == 0:
                elapsed = (time.monotonic() - started) / 60
                eta = elapsed / update_step * max(0, updates_per_epoch * run_epochs - update_step)
                print(
                    f"epoch={epoch}/{run_epochs} update={update_step}/"
                    f"{updates_per_epoch*run_epochs} window_loss="
                    f"{window_loss/max(1,window_batches):.5f} "
                    f"lr_encoder={optimizer.param_groups[0]['lr']:.3e} "
                    f"elapsed_min={elapsed:.1f} eta_min={eta:.1f}"
                )
                window_loss = 0.0
                window_batches = 0

        count = max(1, len(train_loader))
        message = (
            f"epoch_end={epoch}/{run_epochs} loss={totals['loss']/count:.5f} "
            f"action={totals['action']/count:.5f} "
            f"prototype={totals['prototype']/count:.5f} "
            f"group={totals['group']/count:.5f}"
        )
        if valid_loader is None:
            print(message)
            continue

        validation_logits, validation_labels = collect_logits(
            model, valid_loader, device, dtype
        )
        raw_score = macro_f1(
            validation_logits,
            validation_labels,
            np.zeros(len(ACTIONS), dtype=np.float32),
        )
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
            best_adapter = capture_adapter_state(model.encoder)
            best_head = {
                name: value.detach().cpu().clone()
                for name, value in model.head.state_dict().items()
            }
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                print(f"early_stopping epoch={epoch} best_epoch={best_epoch}")
                break

    if best_adapter is None or best_head is None:
        best_adapter = capture_adapter_state(model.encoder)
        best_head = {
            name: value.detach().cpu().clone()
            for name, value in model.head.state_dict().items()
        }
        best_score = float("nan")
    return best_adapter, best_head, best_bias, best_epoch, best_score


def create_training_model(
    base_dir: Path,
    structured_dim: int,
    tokenizer: Any,
    args: argparse.Namespace,
    device: torch.device,
    dtype: torch.dtype,
) -> QwenActionModel:
    encoder = load_base_encoder(base_dir, device, dtype, for_training=True)
    prototypes = initialize_prototypes(encoder, tokenizer, device)
    hidden_size = int(encoder.config.hidden_size)
    encoder = attach_lora(encoder, args)
    head = PrototypeActionHead(
        hidden_size,
        structured_dim,
        prototypes,
        args.structured_hidden,
        args.dropout,
    ).to(device)
    return QwenActionModel(encoder, head)


def save_artifact(
    output_dir: Path,
    model: QwenActionModel,
    adapter_state: dict[str, torch.Tensor],
    head_state: dict[str, torch.Tensor],
    feature_config: dict[str, Any],
    bias: np.ndarray,
    best_epoch: int,
    validation_macro_f1: float,
    trained_on_full: bool,
    planned_epochs: int,
    args: argparse.Namespace,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    restore_adapter_state(model.encoder, adapter_state)
    model.encoder.save_pretrained(
        output_dir / "adapter", safe_serialization=True
    )
    save_file(
        {name: value.contiguous() for name, value in head_state.items()},
        output_dir / "head.safetensors",
    )
    config = {
        "experiment": "15_qwen3_embedding_lora_prototype",
        "base_model": "Qwen/Qwen3-Embedding-0.6B",
        "actions": list(ACTIONS),
        "action_descriptions": ACTION_DESCRIPTIONS,
        "feature_config": feature_config,
        "hidden_size": int(model.head.semantic_norm.normalized_shape[0]),
        "structured_hidden": args.structured_hidden,
        "dropout": args.dropout,
        "max_length": args.max_length,
        "recent_events": args.recent_events,
        "class_bias": bias.tolist(),
        "best_epoch": best_epoch,
        "planned_epochs": planned_epochs,
        "validation_macro_f1": validation_macro_f1,
        "trained_on_full": trained_on_full,
        "precision": args.precision,
        "lora_last_layers": args.lora_last_layers,
        "lora_rank": args.lora_rank,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
    }
    (output_dir / "qwen15_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"qwen15_artifact_saved={output_dir} trained_on_full={trained_on_full} "
        f"best_epoch={best_epoch} validation_macro_f1={validation_macro_f1:.6f}"
    )


def load_artifact_config(path: Path) -> dict[str, Any]:
    config = json.loads((path / "qwen15_config.json").read_text(encoding="utf-8"))
    if tuple(config["actions"]) != ACTIONS:
        raise ValueError("Qwen15 artifact action order is incompatible")
    return config


def load_inference_model(
    base_dir: Path,
    artifact_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[QwenActionModel, Any, dict[str, Any]]:
    from peft import PeftModel

    config = load_artifact_config(artifact_dir)
    tokenizer = load_tokenizer(base_dir)
    encoder = load_base_encoder(base_dir, device, dtype, for_training=False)
    encoder = PeftModel.from_pretrained(
        encoder,
        artifact_dir / "adapter",
        is_trainable=False,
        local_files_only=True,
    )
    head = PrototypeActionHead(
        int(config["hidden_size"]),
        int(config["feature_config"]["structured_dim"]),
        torch.zeros(len(ACTIONS), int(config["hidden_size"])),
        int(config["structured_hidden"]),
        float(config["dropout"]),
    )
    head.load_state_dict(
        load_file(artifact_dir / "head.safetensors", device="cpu"), strict=True
    )
    model = QwenActionModel(encoder, head.to(device)).eval()
    return model, tokenizer, config


@torch.no_grad()
def predict_probabilities(
    samples: list[dict[str, Any]],
    base_dir: Path,
    artifact_dir: Path,
    batch_size: int = 8,
    precision: str = "fp16",
    num_workers: int = 0,
) -> np.ndarray:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = model_dtype(device, precision)
    model, tokenizer, config = load_inference_model(
        base_dir, artifact_dir, device, dtype
    )
    texts = [
        serialize_context(sample, int(config["recent_events"])) for sample in samples
    ]
    structured = torch.from_numpy(
        structured_matrix(samples, config["feature_config"])
    )
    labels = torch.zeros(len(samples), dtype=torch.long)
    loader = make_loader(
        texts,
        structured,
        labels,
        np.arange(len(samples)),
        tokenizer,
        int(config["max_length"]),
        batch_size,
        False,
        num_workers,
        device.type == "cuda",
    )
    bias = torch.tensor(config["class_bias"], device=device, dtype=torch.float32)
    rows: list[np.ndarray] = []
    for batch in loader:
        batch = move_batch(batch, device)
        with autocast_context(device, dtype):
            output = model(
                batch["input_ids"], batch["attention_mask"], batch["structured"]
            )
        rows.append(
            torch.softmax(output["logits"].float() + bias, dim=-1).cpu().numpy()
        )
    return np.concatenate(rows).astype(np.float32, copy=False)


def write_submission(
    data_dir: Path,
    base_dir: Path,
    artifact_dir: Path,
    output_path: Path,
    batch_size: int,
    precision: str,
) -> None:
    samples = load_jsonl(data_dir / "test.jsonl")
    probabilities = predict_probabilities(
        samples, base_dir, artifact_dir, batch_size, precision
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
        "--mode", choices=("validate", "train-full", "predict"), default="validate"
    )
    parser.add_argument("--data-dir", type=Path, default=Path("./data"))
    parser.add_argument("--base-dir", type=Path, required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("./artifacts/qwen3_15_validation")
    )
    parser.add_argument(
        "--validation-dir", type=Path, default=Path("./artifacts/qwen3_15_validation")
    )
    parser.add_argument(
        "--submission-out", type=Path, default=Path("./output/qwen3_15.csv")
    )
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--grad-accumulation", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--recent-events", type=int, default=8)
    parser.add_argument("--encoder-lr", type=float, default=1e-4)
    parser.add_argument("--head-lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--lora-last-layers", type=int, default=8)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--structured-hidden", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument(
        "--class-weight",
        choices=("none", "balanced", "sqrt_balanced"),
        default="sqrt_balanced",
    )
    parser.add_argument("--focal-gamma", type=float, default=1.0)
    parser.add_argument("--label-smoothing", type=float, default=0.02)
    parser.add_argument("--prototype-loss-weight", type=float, default=0.25)
    parser.add_argument("--group-loss-weight", type=float, default=0.10)
    parser.add_argument("--valid-size", type=float, default=0.20)
    parser.add_argument("--patience", type=int, default=1)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--calibration-rounds", type=int, default=2)
    parser.add_argument("--calibration-max-abs", type=float, default=0.6)
    parser.add_argument("--calibration-step", type=float, default=0.1)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--precision", choices=("auto", "fp16", "bf16", "fp32"), default="fp16")
    parser.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--log-steps", type=int, default=100)
    parser.add_argument("--max-code-languages", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    if args.mode == "predict":
        write_submission(
            args.data_dir,
            args.base_dir,
            args.output_dir,
            args.submission_out,
            args.eval_batch_size,
            args.precision,
        )
        return

    samples = load_jsonl(args.data_dir / "train.jsonl", limit=args.limit)
    label_map = load_labels(args.data_dir / "train_labels.csv")
    sample_ids = [str(sample.get("id", "")) for sample in samples]
    labels_np = np.asarray(
        [ACTION_TO_LABEL[label_map[sample_id]] for sample_id in sample_ids],
        dtype=np.int64,
    )
    labels = torch.from_numpy(labels_np)
    texts = [serialize_context(sample, args.recent_events) for sample in samples]
    tokenizer = load_tokenizer(args.base_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = model_dtype(device, args.precision)

    if args.mode == "train-full":
        validation_config = load_artifact_config(args.validation_dir)
        if validation_config.get("trained_on_full", False):
            raise ValueError("--validation-dir must point to a validation artifact")
        feature_config = validation_config["feature_config"]
        structured = torch.from_numpy(structured_matrix(samples, feature_config))
        run_epochs = int(validation_config["best_epoch"])
        schedule_epochs = int(validation_config["planned_epochs"])
        args.max_length = int(validation_config["max_length"])
        args.recent_events = int(validation_config["recent_events"])
        # A full-data refit must recreate the exact architecture selected by
        # validation.  Environment variables passed to train-full must not
        # silently change adapter/head shapes or regularization.
        args.lora_last_layers = int(validation_config["lora_last_layers"])
        args.lora_rank = int(validation_config["lora_rank"])
        args.lora_alpha = int(validation_config["lora_alpha"])
        args.lora_dropout = float(validation_config["lora_dropout"])
        args.structured_hidden = int(validation_config["structured_hidden"])
        args.dropout = float(validation_config["dropout"])
        texts = [serialize_context(sample, args.recent_events) for sample in samples]
        model = create_training_model(
            args.base_dir,
            int(structured.shape[1]),
            tokenizer,
            args,
            device,
            dtype,
        )
        loader = make_loader(
            texts,
            structured,
            labels,
            np.arange(len(samples)),
            tokenizer,
            args.max_length,
            args.batch_size,
            True,
            args.num_workers,
            device.type == "cuda",
        )
        adapter_state, head_state, _, _, _ = train_model(
            model,
            loader,
            None,
            labels,
            run_epochs,
            schedule_epochs,
            args,
            device,
            dtype,
        )
        save_artifact(
            args.output_dir,
            model,
            adapter_state,
            head_state,
            feature_config,
            np.asarray(validation_config["class_bias"], dtype=np.float32),
            run_epochs,
            float(validation_config["validation_macro_f1"]),
            True,
            schedule_epochs,
            args,
        )
        return

    feature_config = build_feature_config(samples, args.max_code_languages)
    structured = torch.from_numpy(structured_matrix(samples, feature_config))
    groups = np.asarray([session_id(sample_id) for sample_id in sample_ids])
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=args.valid_size, random_state=args.seed
    )
    train_indices, valid_indices = next(
        splitter.split(labels_np, labels_np, groups=groups)
    )
    print(
        f"split=train:{len(train_indices):,} valid:{len(valid_indices):,} "
        f"sessions={len(set(groups)):,} structured_dim={structured.shape[1]}"
    )
    model = create_training_model(
        args.base_dir,
        int(structured.shape[1]),
        tokenizer,
        args,
        device,
        dtype,
    )
    train_loader = make_loader(
        texts,
        structured,
        labels,
        train_indices,
        tokenizer,
        args.max_length,
        args.batch_size,
        True,
        args.num_workers,
        device.type == "cuda",
    )
    valid_loader = make_loader(
        texts,
        structured,
        labels,
        valid_indices,
        tokenizer,
        args.max_length,
        args.eval_batch_size,
        False,
        args.num_workers,
        device.type == "cuda",
    )
    adapter_state, head_state, bias, best_epoch, best_score = train_model(
        model,
        train_loader,
        valid_loader,
        labels[torch.as_tensor(train_indices)],
        args.epochs,
        args.epochs,
        args,
        device,
        dtype,
    )
    restore_adapter_state(model.encoder, adapter_state)
    model.head.load_state_dict(head_state, strict=True)
    validation_logits, validation_labels = collect_logits(
        model, valid_loader, device, dtype
    )
    predictions = (validation_logits + bias[None, :]).argmax(axis=1)
    print_per_class(validation_labels, predictions)
    save_artifact(
        args.output_dir,
        model,
        adapter_state,
        head_state,
        feature_config,
        bias,
        best_epoch,
        best_score,
        False,
        args.epochs,
        args,
    )


if __name__ == "__main__":
    main()
