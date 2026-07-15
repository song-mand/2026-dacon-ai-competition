"""Experiment 29: label-semantic graph queries over mDeBERTa token states.

The model integrates four ideas at representation time instead of adding a
post-hoc classifier: semantic action descriptions, a fold-local action graph,
action-to-token cross-attention, and confusion-aware prototype losses.  It
warm-starts from an experiment-06 compatible artifact and keeps that predictor
as a zero-change residual baseline.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import GroupShuffleSplit
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

from mdeberta_06_multimodal import (
    ACTION_GROUPS,
    ACTIONS,
    ACTION_TO_GROUP,
    ACTION_TO_LABEL,
    LABEL_TO_GROUP,
    ActionDataset,
    MultimodalActionClassifier,
    amp_settings,
    batch_to_device,
    class_weights,
    current_prompt,
    encoder_layers,
    focal_cross_entropy,
    load_artifact,
    load_jsonl,
    load_labels,
    make_collate,
    previous_actions,
    safe_list,
    session_id,
    set_seed,
)
from mdeberta_11_cached_reuse import CachedMacroHead


ACTION_DESCRIPTIONS = (
    "read_file. The exact file path is known and its contents must be inspected. "
    "정확한 파일 경로가 알려져 있으며 파일 내용을 읽어야 한다.",
    "grep_search. A string, symbol, or code fragment is known but its location must be searched. "
    "문자열이나 심볼은 알지만 어느 파일에 있는지 검색해야 한다.",
    "list_directory. Inspect the immediate files and folders inside a known directory. "
    "알려진 디렉터리 바로 아래의 파일과 폴더 목록을 확인한다.",
    "glob_pattern. Find file paths by wildcard, extension, or path pattern. "
    "와일드카드, 확장자 또는 경로 패턴으로 파일 후보를 찾는다.",
    "edit_file. Modify an existing file directly. 기존 파일의 내용을 직접 수정한다.",
    "write_file. Create a new file or replace a complete file. 새 파일을 만들거나 전체 파일을 작성한다.",
    "apply_patch. Apply a localized diff patch to one or more existing files. "
    "기존 파일에 국소적인 diff 패치를 적용한다.",
    "run_bash. Execute a shell command for a general development operation. "
    "일반적인 개발 작업을 위해 셸 명령을 실행한다.",
    "run_tests. Run a test suite or targeted tests to verify behavior. "
    "동작 검증을 위해 테스트 전체 또는 일부를 실행한다.",
    "lint_or_typecheck. Run static linting or type checking without executing tests. "
    "테스트가 아닌 린트 또는 정적 타입 검사를 수행한다.",
    "ask_user. Required information, permission, or a consequential choice is missing. "
    "진행에 필수적인 정보, 권한 또는 중요한 선택이 누락되어 사용자에게 질문한다.",
    "plan_task. Form a multi-step implementation plan before performing a complex task. "
    "복잡한 작업을 실행하기 전에 여러 단계의 계획을 세운다.",
    "web_search. Current or external information must be retrieved from the internet. "
    "최신 정보나 외부 자료를 인터넷에서 검색해야 한다.",
    "respond_only. Answer the user directly without invoking a tool. "
    "도구를 사용하지 않고 사용자에게 직접 답변한다.",
)

ACTION_KEYWORDS = (
    "read open inspect show content file path 읽어 열어 내용 보여 파일 경로",
    "grep search find symbol occurrence definition reference 검색 찾아 심볼 정의 참조 어디",
    "list directory folder entries children files 목록 디렉터리 폴더 내부",
    "glob wildcard extension pattern matching paths 확장자 패턴 와일드카드 경로",
    "edit modify change update existing 수정 변경 업데이트 기존",
    "write create new file save generate 작성 생성 새 파일 저장",
    "patch diff hunk apply_patch localized 패치 차이 적용",
    "bash shell command terminal execute run 셸 명령 터미널 실행",
    "test pytest unittest spec verify 테스트 검증",
    "lint typecheck mypy eslint static type 린트 타입 정적",
    "ask clarify missing permission choose question 확인 질문 권한 선택 부족",
    "plan steps strategy todo approach 계획 단계 전략",
    "web internet online latest current documentation search 웹 인터넷 최신 문서",
    "answer explain respond summary direct 답변 설명 요약",
)

CONFUSION_PAIRS = (
    ("read_file", "grep_search"),
    ("read_file", "list_directory"),
    ("grep_search", "glob_pattern"),
    ("list_directory", "glob_pattern"),
    ("edit_file", "apply_patch"),
    ("edit_file", "write_file"),
    ("write_file", "apply_patch"),
    ("run_bash", "run_tests"),
    ("run_bash", "lint_or_typecheck"),
    ("run_tests", "lint_or_typecheck"),
    ("ask_user", "plan_task"),
    ("ask_user", "respond_only"),
    ("plan_task", "respond_only"),
    ("plan_task", "web_search"),
)

PROTECTED_ACTIONS = {
    ACTION_TO_LABEL[name]
    for name in ("edit_file", "write_file", "apply_patch", "run_bash", "run_tests", "respond_only")
}


def read_id_manifest(path: Path | None) -> set[str]:
    if path is None:
        return set()
    values = {line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}
    if not values:
        raise ValueError(f"Empty id manifest: {path}")
    return values


def labels_for_samples(samples: list[dict[str, Any]], label_map: dict[str, str]) -> np.ndarray:
    ids = [str(sample.get("id", "")) for sample in samples]
    missing = [sample_id for sample_id in ids if sample_id not in label_map]
    if missing:
        raise ValueError(f"Missing labels for {len(missing)} rows; first={missing[0]}")
    return np.asarray([ACTION_TO_LABEL[label_map[sample_id]] for sample_id in ids], dtype=np.int64)


def build_hard_negative_mask() -> torch.Tensor:
    mask = torch.zeros((len(ACTIONS), len(ACTIONS)), dtype=torch.bool)
    for row, action in enumerate(ACTIONS):
        for column, candidate in enumerate(ACTIONS):
            if row != column and ACTION_TO_GROUP[action] == ACTION_TO_GROUP[candidate]:
                mask[row, column] = True
    for left, right in CONFUSION_PAIRS:
        i, j = ACTION_TO_LABEL[left], ACTION_TO_LABEL[right]
        mask[i, j] = True
        mask[j, i] = True
    return mask


def build_action_graph(
    samples: list[dict[str, Any]], labels: np.ndarray
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return graph attention bias, dynamic transition prior, and hard negatives.

    Every count is derived only from the caller's training rows.  Row zero in
    transition_prior is the no-history prior; rows 1..14 correspond to the
    previous action ids used by the base feature pipeline.
    """
    counts = np.full((len(ACTIONS) + 1, len(ACTIONS)), 0.5, dtype=np.float64)
    class_counts = np.bincount(labels, minlength=len(ACTIONS)).astype(np.float64) + 0.5
    counts[0] += class_counts
    for sample, target in zip(samples, labels, strict=True):
        actions = previous_actions(sample)
        previous = ACTION_TO_LABEL.get(actions[-1], -1) + 1 if actions else 0
        counts[previous, int(target)] += 1.0
    transition = counts / counts.sum(axis=1, keepdims=True)
    transition_log = np.log(transition + 1e-12)
    transition_log -= transition_log.mean(axis=1, keepdims=True)

    directed = transition[1:]
    graph = np.log1p(100.0 * (directed + directed.T))
    for i, left in enumerate(ACTIONS):
        for j, right in enumerate(ACTIONS):
            if i != j and ACTION_TO_GROUP[left] == ACTION_TO_GROUP[right]:
                graph[i, j] += 1.0
    for left, right in CONFUSION_PAIRS:
        i, j = ACTION_TO_LABEL[left], ACTION_TO_LABEL[right]
        graph[i, j] += 1.5
        graph[j, i] += 1.5
    graph[np.diag_indices_from(graph)] += 2.0
    graph = graph / graph.sum(axis=1, keepdims=True)
    graph_bias = np.log(graph + 1e-6)
    graph_bias -= graph_bias.max(axis=1, keepdims=True)
    graph_bias = np.clip(graph_bias, -8.0, 0.0)
    return (
        torch.tensor(graph_bias, dtype=torch.float32),
        torch.tensor(transition_log, dtype=torch.float32),
        build_hard_negative_mask(),
    )


@torch.no_grad()
def encode_action_descriptions(
    encoder: nn.Module, tokenizer: Any, device: torch.device
) -> torch.Tensor:
    encoded = tokenizer(
        list(ACTION_DESCRIPTIONS),
        padding=True,
        truncation=True,
        max_length=96,
        return_tensors="pt",
    )
    encoded = {key: value.to(device) for key, value in encoded.items()}
    encoder.eval()
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        hidden = encoder(**encoded).last_hidden_state
    mask = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
    pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
    return pooled.float().cpu()


def keyword_token_table(tokenizer: Any) -> torch.Tensor:
    special = set(int(value) for value in tokenizer.all_special_ids)
    rows: list[list[int]] = []
    for text in ACTION_KEYWORDS:
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        rows.append(sorted({int(value) for value in ids if int(value) not in special}))
    width = max(len(row) for row in rows)
    table = torch.full((len(ACTIONS), width), -1, dtype=torch.long)
    for index, row in enumerate(rows):
        table[index, : len(row)] = torch.tensor(row, dtype=torch.long)
    return table


class ActionGraphLayer(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.attention = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim * 2, dim)
        )
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, nodes: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        update, _ = self.attention(
            nodes, nodes, nodes, attn_mask=bias.to(dtype=nodes.dtype), need_weights=False
        )
        nodes = self.norm1(nodes + update)
        return self.norm2(nodes + self.ffn(nodes))


class LabelGraphActionClassifier(nn.Module):
    def __init__(
        self,
        base: MultimodalActionClassifier,
        base_head: CachedMacroHead,
        base_class_bias: torch.Tensor,
        base_correction_weight: float,
        description_embeddings: torch.Tensor,
        graph_bias: torch.Tensor,
        transition_prior: torch.Tensor,
        hard_negative_mask: torch.Tensor,
        semantic_dim: int = 256,
        attention_heads: int = 4,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.base = base
        self.base_head = base_head
        hidden_size = int(base.encoder.config.hidden_size)
        fusion_dim = int(base.classifier[0].normalized_shape[0])
        if description_embeddings.shape != (len(ACTIONS), hidden_size):
            raise ValueError(
                f"description embeddings must be {(len(ACTIONS), hidden_size)}, "
                f"got {tuple(description_embeddings.shape)}"
            )
        self.semantic_dim = semantic_dim
        self.register_buffer("description_embeddings", description_embeddings.float())
        self.register_buffer("base_class_bias", base_class_bias.float())
        self.register_buffer(
            "base_correction_weight", torch.tensor(float(base_correction_weight), dtype=torch.float32)
        )
        self.register_buffer("graph_bias", graph_bias.float())
        self.register_buffer("transition_prior", transition_prior.float())
        self.register_buffer("hard_negative_mask", hard_negative_mask.bool())
        self.register_buffer(
            "label_to_group",
            torch.tensor([ACTION_TO_GROUP[action] for action in ACTIONS], dtype=torch.long),
        )

        self.semantic_projection = nn.Linear(hidden_size, semantic_dim, bias=False)
        nn.init.orthogonal_(self.semantic_projection.weight)
        self.learned_action = nn.Parameter(torch.zeros(len(ACTIONS), semantic_dim))
        nn.init.normal_(self.learned_action, std=0.01)
        self.graph_layer = ActionGraphLayer(semantic_dim, attention_heads, dropout)
        self.graph_gate_logit = nn.Parameter(torch.tensor(-2.0))

        self.global_projection = nn.Sequential(
            nn.LayerNorm(fusion_dim), nn.Linear(fusion_dim, semantic_dim), nn.GELU()
        )
        self.query_modulation = nn.Linear(semantic_dim, semantic_dim)
        self.cross_attention = nn.MultiheadAttention(
            semantic_dim, attention_heads, dropout=dropout, batch_first=True
        )
        self.cross_norm = nn.LayerNorm(semantic_dim)
        self.residual_head = nn.Sequential(
            nn.LayerNorm(semantic_dim * 4),
            nn.Linear(semantic_dim * 4, semantic_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(semantic_dim, 1),
        )
        nn.init.zeros_(self.residual_head[-1].weight)
        nn.init.zeros_(self.residual_head[-1].bias)
        self.group_head = nn.Sequential(
            nn.LayerNorm(semantic_dim),
            nn.Linear(semantic_dim, semantic_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(semantic_dim // 2, len(ACTION_GROUPS)),
        )
        self.entailment_temperature = nn.Parameter(torch.tensor(math.log(8.0)))
        self.entailment_bias = nn.Parameter(torch.zeros(len(ACTIONS)))
        self.residual_gate_logits = nn.Parameter(torch.full((len(ACTIONS),), -1.5))
        self.entailment_gate_logits = nn.Parameter(torch.full((len(ACTIONS),), -4.0))
        self.group_gate_logit = nn.Parameter(torch.tensor(-4.0))
        self.transition_gate_logit = nn.Parameter(torch.tensor(-4.0))

    def _base_states(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        categorical: torch.Tensor,
        numeric: torch.Tensor,
        action_sequence: torch.Tensor,
        token_type_ids: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        encoder_kwargs: dict[str, torch.Tensor] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if token_type_ids is not None:
            encoder_kwargs["token_type_ids"] = token_type_ids
        token_states = self.base.encoder(**encoder_kwargs).last_hidden_state
        categorical_vector = torch.cat(
            [embedding(categorical[:, i]) for i, embedding in enumerate(self.base.categorical_embeddings)],
            dim=-1,
        )
        numeric_vector = self.base.numeric_mlp(numeric)
        positions = torch.arange(action_sequence.shape[1], device=action_sequence.device).unsqueeze(0)
        action_states = self.base.action_embedding(action_sequence) + self.base.action_position(positions)
        original_padding = action_sequence.eq(0)
        safe_padding = original_padding.clone()
        safe_padding[safe_padding.all(dim=1), 0] = False
        action_states = self.base.action_encoder(action_states, src_key_padding_mask=safe_padding)
        valid = (~original_padding).unsqueeze(-1).to(action_states.dtype)
        action_vector = (action_states * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
        fusion = torch.cat(
            (token_states[:, 0], categorical_vector, numeric_vector, action_vector), dim=-1
        )
        raw_base_logits = self.base.classifier(fusion)
        head_logits = self.base_head(fusion, raw_base_logits)["logits"]
        baseline_logits = raw_base_logits + self.base_correction_weight * (
            head_logits - raw_base_logits
        )
        baseline_logits = baseline_logits + self.base_class_bias.unsqueeze(0)
        return token_states, fusion, baseline_logits

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        categorical: torch.Tensor,
        numeric: torch.Tensor,
        action_sequence: torch.Tensor,
        token_type_ids: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        token_states, fusion, base_logits = self._base_states(
            input_ids, attention_mask, categorical, numeric, action_sequence, token_type_ids
        )
        token_semantic = F.normalize(self.semantic_projection(token_states), dim=-1)
        initial_queries = self.semantic_projection(self.description_embeddings) + self.learned_action
        graph_queries = self.graph_layer(initial_queries.unsqueeze(0), self.graph_bias).squeeze(0)
        queries = initial_queries + torch.sigmoid(self.graph_gate_logit) * (graph_queries - initial_queries)
        queries = F.normalize(queries, dim=-1)

        global_state = self.global_projection(fusion)
        modulation = 0.10 * torch.tanh(self.query_modulation(global_state)).unsqueeze(1)
        batch_queries = F.normalize(queries.unsqueeze(0) + modulation, dim=-1)
        context, attention = self.cross_attention(
            batch_queries,
            token_semantic,
            token_semantic,
            key_padding_mask=attention_mask.eq(0),
            need_weights=True,
            average_attn_weights=True,
        )
        context = self.cross_norm(batch_queries + context)

        token_similarity = torch.einsum("bad,btd->bat", batch_queries, token_semantic)
        token_similarity = token_similarity.masked_fill(attention_mask[:, None, :].eq(0), -1e4)
        top_k = min(2, token_similarity.shape[-1])
        late_similarity = token_similarity.topk(top_k, dim=-1).values.mean(dim=-1)
        temperature = self.entailment_temperature.exp().clamp(1.0, 30.0)
        entailment_logits = temperature * late_similarity + self.entailment_bias
        entailment_logits = entailment_logits - entailment_logits.mean(dim=-1, keepdim=True)

        expanded_global = global_state.unsqueeze(1).expand(-1, len(ACTIONS), -1)
        residual_features = torch.cat(
            (context, batch_queries, context * batch_queries, expanded_global), dim=-1
        )
        residual_logits = self.residual_head(residual_features).squeeze(-1)
        residual_logits = residual_logits - residual_logits.mean(dim=-1, keepdim=True)

        group_logits = self.group_head(global_state)
        group_prior = group_logits[:, self.label_to_group]
        group_prior = group_prior - group_prior.mean(dim=-1, keepdim=True)

        positions = torch.arange(action_sequence.shape[1], device=action_sequence.device).unsqueeze(0)
        last_position = torch.where(action_sequence.ne(0), positions, -1).max(dim=1).values
        safe_position = last_position.clamp_min(0).unsqueeze(1)
        last_action = action_sequence.gather(1, safe_position).squeeze(1)
        last_action = torch.where(last_position.ge(0), last_action, torch.zeros_like(last_action))
        transition_logits = self.transition_prior[last_action]

        logits = (
            base_logits
            + torch.sigmoid(self.residual_gate_logits).unsqueeze(0) * residual_logits
            + torch.sigmoid(self.entailment_gate_logits).unsqueeze(0) * entailment_logits
            + torch.sigmoid(self.group_gate_logit) * group_prior
            + torch.sigmoid(self.transition_gate_logit) * transition_logits
        )
        return {
            "logits": logits,
            "base_logits": base_logits,
            "entailment_logits": entailment_logits,
            "group_logits": group_logits,
            "action_context": context,
            "action_queries": batch_queries,
            "attention": attention,
        }


def configure_training(model: LabelGraphActionClassifier, unfreeze_last_layers: int) -> None:
    for parameter in model.base.parameters():
        parameter.requires_grad_(False)
    for parameter in model.base_head.parameters():
        parameter.requires_grad_(False)
    layers = encoder_layers(model.base.encoder)
    if unfreeze_last_layers < 0 or unfreeze_last_layers > len(layers):
        raise ValueError(f"unfreeze-last-layers must be between 0 and {len(layers)}")
    if unfreeze_last_layers:
        for layer in layers[-unfreeze_last_layers:]:
            for parameter in layer.parameters():
                parameter.requires_grad_(True)
    encoder_trainable = sum(
        parameter.numel() for parameter in model.base.encoder.parameters() if parameter.requires_grad
    )
    new_trainable = sum(
        parameter.numel()
        for name, parameter in model.named_parameters()
        if not name.startswith("base.") and parameter.requires_grad
    )
    print(
        f"encoder_layers_unfrozen={unfreeze_last_layers}/{len(layers)} "
        f"encoder_trainable={encoder_trainable:,} label_graph_trainable={new_trainable:,}"
    )


def set_training_modes(model: LabelGraphActionClassifier, unfreeze_last_layers: int) -> None:
    model.train()
    model.base.eval()
    model.base_head.eval()
    if unfreeze_last_layers:
        for layer in encoder_layers(model.base.encoder)[-unfreeze_last_layers:]:
            layer.train()


def hard_negative_margin_loss(
    scores: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor, margin: float
) -> torch.Tensor:
    true_scores = scores.gather(1, labels.unsqueeze(1)).squeeze(1)
    negative_mask = mask[labels]
    negative_scores = scores.masked_fill(~negative_mask, -1e4).max(dim=1).values
    return F.relu(margin - true_scores + negative_scores).mean()


def keyword_attention_loss(
    attention: torch.Tensor,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
    keyword_ids: torch.Tensor,
) -> torch.Tensor:
    selected_ids = keyword_ids[labels]
    matches = input_ids.unsqueeze(-1).eq(selected_ids.unsqueeze(1))
    matches &= selected_ids.unsqueeze(1).ge(0)
    matches = matches.any(dim=-1) & attention_mask.bool()
    available = matches.any(dim=1)
    if not bool(available.any()):
        return attention.sum() * 0.0
    batch_index = torch.arange(labels.shape[0], device=labels.device)
    true_attention = attention[batch_index, labels]
    mass = (true_attention * matches.to(true_attention.dtype)).sum(dim=1)
    return -torch.log(mass[available].clamp_min(1e-6)).mean()


def compute_loss(
    output: dict[str, torch.Tensor],
    batch: dict[str, Any],
    weights: torch.Tensor | None,
    keyword_ids: torch.Tensor,
    args: argparse.Namespace,
) -> tuple[torch.Tensor, dict[str, float]]:
    labels = batch["labels"]
    action = focal_cross_entropy(
        output["logits"], labels, weights, args.focal_gamma, args.label_smoothing
    )
    entailment = F.cross_entropy(output["entailment_logits"], labels)
    group_labels = LABEL_TO_GROUP.to(labels.device)[labels]
    group = F.cross_entropy(output["group_logits"], group_labels)
    pair = hard_negative_margin_loss(
        output["entailment_logits"], labels, output_mask(output, labels), args.pair_margin
    )
    row = torch.arange(labels.shape[0], device=labels.device)
    true_context = F.normalize(output["action_context"][row, labels], dim=-1)
    true_query = F.normalize(output["action_queries"][row, labels], dim=-1)
    prototype = (1.0 - (true_context * true_query).sum(dim=-1)).mean()
    keyword = keyword_attention_loss(
        output["attention"], batch["input_ids"], batch["attention_mask"], labels, keyword_ids
    )
    temperature = args.distill_temperature
    distill = F.kl_div(
        F.log_softmax(output["logits"] / temperature, dim=-1),
        F.softmax(output["base_logits"].detach() / temperature, dim=-1),
        reduction="batchmean",
    ) * temperature**2
    total = (
        action
        + args.entailment_weight * entailment
        + args.group_weight * group
        + args.pair_weight * pair
        + args.prototype_weight * prototype
        + args.keyword_weight * keyword
        + args.distill_weight * distill
    )
    parts = {
        "action": float(action.detach().cpu()),
        "entail": float(entailment.detach().cpu()),
        "group": float(group.detach().cpu()),
        "pair": float(pair.detach().cpu()),
        "proto": float(prototype.detach().cpu()),
        "keyword": float(keyword.detach().cpu()),
        "distill": float(distill.detach().cpu()),
    }
    return total, parts


def output_mask(output: dict[str, torch.Tensor], labels: torch.Tensor) -> torch.Tensor:
    # The mask is a model buffer but keeping it out of the serialized output
    # dictionary makes inference output smaller.  It is attached during train.
    mask = output.get("hard_negative_mask")
    if mask is None:
        raise RuntimeError("hard_negative_mask was not attached to training output")
    return mask


@torch.no_grad()
def collect_logits(
    model: LabelGraphActionClassifier,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    logits: list[np.ndarray] = []
    base_logits: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    for batch in loader:
        batch = batch_to_device(batch, device)
        inputs = {key: batch[key] for key in (
            "input_ids", "attention_mask", "categorical", "numeric", "action_sequence", "token_type_ids"
        ) if key in batch}
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            output = model(**inputs)
        logits.append(output["logits"].float().cpu().numpy())
        base_logits.append(output["base_logits"].float().cpu().numpy())
        labels.append(batch["labels"].cpu().numpy())
    return np.concatenate(logits), np.concatenate(base_logits), np.concatenate(labels)


def macro_f1_from_logits(labels: np.ndarray, logits: np.ndarray, bias: np.ndarray | None = None) -> float:
    adjusted = logits if bias is None else logits + bias[None, :]
    return float(f1_score(labels, adjusted.argmax(axis=1), average="macro"))


def tune_class_bias(labels: np.ndarray, logits: np.ndarray) -> tuple[np.ndarray, float]:
    bias = np.zeros(len(ACTIONS), dtype=np.float32)
    best = macro_f1_from_logits(labels, logits, bias)
    for step in (0.20, 0.10, 0.05):
        for _ in range(2):
            changed = False
            for column in range(len(ACTIONS)):
                best_value = float(bias[column])
                for candidate in (best_value - step, best_value + step):
                    trial = bias.copy()
                    trial[column] = candidate
                    trial -= trial.mean()
                    score = macro_f1_from_logits(labels, logits, trial)
                    if score > best + 1e-9:
                        best, bias, best_value, changed = score, trial, candidate, True
            if not changed:
                break
    return bias, best


def save_artifact(
    model: LabelGraphActionClassifier,
    tokenizer: Any,
    base_config: dict[str, Any],
    args: argparse.Namespace,
    class_bias: np.ndarray,
    metrics: dict[str, Any],
) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(args.output_dir / "tokenizer")
    model.base.encoder.config.save_pretrained(args.output_dir / "encoder_config")
    config = {
        "experiment": "29_label_semantic_action_graph",
        "actions": list(ACTIONS),
        "action_descriptions": list(ACTION_DESCRIPTIONS),
        "feature_config": base_config["feature_config"],
        "max_length": args.max_length,
        "base_dropout": float(base_config["dropout"]),
        "base_use_group_head": bool(base_config.get("use_group_head", False)),
        "base_head_dropout": float(model.base_head.residual_head[1].p),
        "base_correction_weight": float(model.base_correction_weight.item()),
        "semantic_dim": args.semantic_dim,
        "attention_heads": args.attention_heads,
        "dropout": args.dropout,
        "class_bias": class_bias.tolist(),
        "metrics": metrics,
        "loss_weights": {
            "entailment": args.entailment_weight,
            "group": args.group_weight,
            "pair": args.pair_weight,
            "prototype": args.prototype_weight,
            "keyword": args.keyword_weight,
            "distill": args.distill_weight,
        },
        "state_dtype": "float16",
    }
    (args.output_dir / "label_graph_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    state: dict[str, torch.Tensor] = {}
    for name, tensor in model.state_dict().items():
        value = tensor.detach().cpu()
        if value.is_floating_point():
            value = value.to(torch.float16)
        state[name] = value.contiguous()
    save_file(state, args.output_dir / "model.safetensors")
    print(f"artifact_saved={args.output_dir}")


def create_empty_model(model_dir: Path) -> tuple[LabelGraphActionClassifier, Any, dict[str, Any]]:
    config = json.loads((model_dir / "label_graph_config.json").read_text(encoding="utf-8"))
    feature = config["feature_config"]
    tokenizer = AutoTokenizer.from_pretrained(model_dir / "tokenizer", local_files_only=True, use_fast=True)
    encoder_config = AutoConfig.from_pretrained(model_dir / "encoder_config", local_files_only=True)
    encoder = AutoModel.from_config(encoder_config, trust_remote_code=False)
    base = MultimodalActionClassifier(
        encoder=encoder,
        categorical_sizes=feature["categorical_sizes"],
        categorical_dims=feature["categorical_dims"],
        num_numeric=len(feature["numeric_mean"]),
        max_actions=feature["max_actions"],
        dropout=float(config["base_dropout"]),
        use_group_head=bool(config.get("base_use_group_head", False)),
    )
    fusion_dim = int(base.classifier[0].normalized_shape[0])
    base_head = CachedMacroHead(fusion_dim, float(config["base_head_dropout"]))
    hidden = int(encoder_config.hidden_size)
    model = LabelGraphActionClassifier(
        base=base,
        base_head=base_head,
        base_class_bias=torch.zeros(len(ACTIONS)),
        base_correction_weight=float(config["base_correction_weight"]),
        description_embeddings=torch.zeros(len(ACTIONS), hidden),
        graph_bias=torch.zeros(len(ACTIONS), len(ACTIONS)),
        transition_prior=torch.zeros(len(ACTIONS) + 1, len(ACTIONS)),
        hard_negative_mask=build_hard_negative_mask(),
        semantic_dim=int(config["semantic_dim"]),
        attention_heads=int(config["attention_heads"]),
        dropout=float(config["dropout"]),
    )
    model.load_state_dict(load_file(model_dir / "model.safetensors", device="cpu"), strict=True)
    return model, tokenizer, config


def load_model(
    model_dir: Path, device: torch.device
) -> tuple[LabelGraphActionClassifier, Any, dict[str, Any]]:
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    model, tokenizer, config = create_empty_model(model_dir)
    if device.type == "cuda":
        model = model.to(device=device, dtype=torch.float16)
    else:
        model = model.to(device=device, dtype=torch.float32)
    model.eval()
    return model, tokenizer, config


def make_loader(
    samples: list[dict[str, Any]],
    labels: np.ndarray | None,
    feature_config: dict[str, Any],
    tokenizer: Any,
    max_length: int,
    batch_size: int,
    shuffle: bool,
    workers: int,
) -> DataLoader:
    return DataLoader(
        ActionDataset(samples, labels, feature_config),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=make_collate(tokenizer, max_length),
    )


def train_model(
    model: LabelGraphActionClassifier,
    tokenizer: Any,
    base_config: dict[str, Any],
    train_loader: DataLoader,
    valid_loader: DataLoader | None,
    train_labels: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
) -> None:
    configure_training(model, args.unfreeze_last_layers)
    model.to(device)
    encoder_parameters = [
        parameter for parameter in model.base.encoder.parameters() if parameter.requires_grad
    ]
    new_parameters = [
        parameter
        for name, parameter in model.named_parameters()
        if not name.startswith("base.") and parameter.requires_grad
    ]
    groups: list[dict[str, Any]] = [{"params": new_parameters, "lr": args.head_lr}]
    if encoder_parameters:
        groups.append({"params": encoder_parameters, "lr": args.encoder_lr})
    optimizer = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    updates_per_epoch = math.ceil(len(train_loader) / args.grad_accumulation)
    total_updates = max(1, updates_per_epoch * args.epochs)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_updates * args.warmup_ratio),
        num_training_steps=total_updates,
    )
    use_amp, amp_dtype = amp_settings(device, args.precision)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)
    weights = class_weights(train_labels, args.class_weight)
    if weights is not None:
        weights = weights.to(device)
    keyword_ids = keyword_token_table(tokenizer).to(device)
    trainable = new_parameters + encoder_parameters
    optimizer.zero_grad(set_to_none=True)
    best_score = -1.0
    best_epoch = 0
    stale = 0
    started = time.monotonic()
    total_steps = len(train_loader) * args.epochs
    calibration_bias = np.zeros(len(ACTIONS), dtype=np.float32)
    if args.calibration_artifact is not None:
        calibration = json.loads(
            (args.calibration_artifact / "label_graph_config.json").read_text(encoding="utf-8")
        )
        calibration_bias = np.asarray(calibration["class_bias"], dtype=np.float32)

    for epoch in range(1, args.epochs + 1):
        set_training_modes(model, args.unfreeze_last_layers)
        running = 0.0
        part_sums: dict[str, float] = {}
        for step, batch in enumerate(train_loader, start=1):
            batch = batch_to_device(batch, device)
            inputs = {key: batch[key] for key in (
                "input_ids", "attention_mask", "categorical", "numeric", "action_sequence", "token_type_ids"
            ) if key in batch}
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                output = model(**inputs)
                output["hard_negative_mask"] = model.hard_negative_mask
                loss, parts = compute_loss(output, batch, weights, keyword_ids, args)
                scaled = loss / args.grad_accumulation
            scaler.scale(scaled).backward()
            running += float(loss.detach().cpu())
            for name, value in parts.items():
                part_sums[name] = part_sums.get(name, 0.0) + value
            if step % args.grad_accumulation == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(trainable, args.max_grad_norm)
                before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if not scaler.is_enabled() or scaler.get_scale() >= before:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            if step % args.log_steps == 0 or step == len(train_loader):
                completed = (epoch - 1) * len(train_loader) + step
                elapsed = time.monotonic() - started
                eta = elapsed / completed * (total_steps - completed)
                part_text = " ".join(
                    f"{name}={value/step:.4f}" for name, value in sorted(part_sums.items())
                )
                print(
                    f"epoch={epoch}/{args.epochs} step={step}/{len(train_loader)} "
                    f"loss={running/step:.5f} {part_text} lr={scheduler.get_last_lr()[0]:.3e} "
                    f"elapsed_min={elapsed/60:.1f} eta_min={eta/60:.1f}"
                )

        if valid_loader is None:
            if epoch == args.epochs:
                metrics = {"trained_on_full": True, "best_epoch": epoch, "approved": True}
                save_artifact(model, tokenizer, base_config, args, calibration_bias, metrics)
            continue

        logits, base_logits, labels = collect_logits(model, valid_loader, device, use_amp, amp_dtype)
        raw = macro_f1_from_logits(labels, logits)
        base_raw = macro_f1_from_logits(labels, base_logits)
        _, base_calibrated = tune_class_bias(labels, base_logits)
        bias, calibrated = tune_class_bias(labels, logits)
        prediction = (logits + bias[None, :]).argmax(axis=1)
        accuracy = float(accuracy_score(labels, prediction))
        gain = calibrated - base_calibrated
        raw_gain = raw - base_raw
        print(
            f"epoch_end={epoch}/{args.epochs} base_raw_macro_f1={base_raw:.6f} "
            f"base_calibrated_macro_f1={base_calibrated:.6f} "
            f"raw_macro_f1={raw:.6f} calibrated_macro_f1={calibrated:.6f} "
            f"raw_gain={raw_gain:+.6f} calibrated_gain={gain:+.6f} accuracy={accuracy:.6f}"
        )
        print(
            classification_report(
                labels,
                prediction,
                labels=list(range(len(ACTIONS))),
                target_names=list(ACTIONS),
                digits=4,
                zero_division=0,
            )
        )
        if calibrated > best_score + 1e-7:
            best_score, best_epoch, stale = calibrated, epoch, 0
            approved = gain >= args.min_dev_gain
            metrics = {
                "trained_on_full": False,
                "best_epoch": epoch,
                "base_raw_macro_f1": base_raw,
                "base_calibrated_macro_f1": base_calibrated,
                "raw_macro_f1": raw,
                "raw_gain": raw_gain,
                "calibrated_macro_f1": calibrated,
                "gain": gain,
                "approved": approved,
                "min_dev_gain": args.min_dev_gain,
            }
            save_artifact(model, tokenizer, base_config, args, bias, metrics)
        else:
            stale += 1
        if stale >= args.patience:
            print(f"early_stopping epoch={epoch} best_epoch={best_epoch}")
            break
    if valid_loader is not None:
        config = json.loads((args.output_dir / "label_graph_config.json").read_text(encoding="utf-8"))
        metrics = config["metrics"]
        print(
            f"quality_gate={'PASS' if metrics['approved'] else 'FAIL'} "
            f"best_epoch={metrics['best_epoch']} gain={metrics['gain']:+.6f} "
            f"required_gain={args.min_dev_gain:.6f}"
        )


@torch.no_grad()
def predict_probabilities(
    samples: list[dict[str, Any]], model_dir: Path, batch_size: int
) -> np.ndarray:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, config = load_model(model_dir, device)
    loader = make_loader(
        samples,
        None,
        config["feature_config"],
        tokenizer,
        int(config["max_length"]),
        batch_size,
        False,
        0,
    )
    use_amp = device.type == "cuda"
    rows: list[np.ndarray] = []
    bias = torch.tensor(config["class_bias"], dtype=torch.float32, device=device)
    for batch in loader:
        batch = batch_to_device(batch, device)
        inputs = {key: batch[key] for key in (
            "input_ids", "attention_mask", "categorical", "numeric", "action_sequence", "token_type_ids"
        ) if key in batch}
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            output = model(**inputs)
        rows.append(torch.softmax(output["logits"].float() + bias, dim=-1).cpu().numpy())
    return np.concatenate(rows)


def write_submission(model_dir: Path, data_dir: Path, output_path: Path, batch_size: int) -> None:
    samples = load_jsonl(data_dir / "test.jsonl")
    ids = [str(sample.get("id", "")) for sample in samples]
    probabilities = predict_probabilities(samples, model_dir, batch_size)
    prediction_map = {
        sample_id: ACTIONS[int(index)]
        for sample_id, index in zip(ids, probabilities.argmax(axis=1), strict=True)
    }
    with (data_dir / "sample_submission.csv").open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != ["id", "action"]:
            raise ValueError(f"Unexpected submission columns: {reader.fieldnames}")
        rows = list(reader)
    sample_ids = [row["id"] for row in rows]
    if len(ids) != len(set(ids)) or set(ids) != set(sample_ids):
        raise ValueError("test.jsonl and sample_submission.csv ids do not match")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["id", "action"])
        writer.writeheader()
        for sample_id in sample_ids:
            writer.writerow({"id": sample_id, "action": prediction_map[sample_id]})
    print(f"submission_saved={output_path} rows={len(rows):,} model=29")


def evaluate_saved(args: argparse.Namespace) -> None:
    if args.evaluation_ids is None:
        raise ValueError("--evaluation-ids is required for evaluate mode")
    samples = load_jsonl(args.data_dir / "train.jsonl")
    label_map = load_labels(args.data_dir / "train_labels.csv")
    requested = read_id_manifest(args.evaluation_ids)
    selected = [sample for sample in samples if str(sample.get("id", "")) in requested]
    if len(selected) != len(requested):
        raise ValueError(f"Evaluation manifest requested {len(requested)} ids, found {len(selected)}")
    labels = labels_for_samples(selected, label_map)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, config = load_model(args.output_dir, device)
    loader = make_loader(
        selected, labels, config["feature_config"], tokenizer, int(config["max_length"]),
        args.eval_batch_size, False, args.num_workers,
    )
    use_amp, amp_dtype = amp_settings(device, args.precision)
    logits, base_logits, labels = collect_logits(model, loader, device, use_amp, amp_dtype)
    bias = np.asarray(config["class_bias"], dtype=np.float32)
    raw = macro_f1_from_logits(labels, logits)
    calibrated = macro_f1_from_logits(labels, logits, bias)
    base = macro_f1_from_logits(labels, base_logits)
    prediction = (logits + bias[None, :]).argmax(axis=1)
    print(
        f"evaluation_rows={len(labels):,} base_macro_f1={base:.6f} raw_macro_f1={raw:.6f} "
        f"calibrated_macro_f1={calibrated:.6f} gain={calibrated-base:+.6f} "
        f"accuracy={accuracy_score(labels, prediction):.6f}"
    )
    print(classification_report(
        labels, prediction, labels=list(range(len(ACTIONS))), target_names=list(ACTIONS),
        digits=4, zero_division=0,
    ))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("validate", "train-full", "evaluate", "predict"), default="validate")
    parser.add_argument("--data-dir", type=Path, default=Path("./data"))
    parser.add_argument("--base-model-dir", type=Path, default=None)
    parser.add_argument("--base-head-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("./artifacts/mdeberta_29_label_graph"))
    parser.add_argument("--submission-out", type=Path, default=Path("./output/mdeberta_29_submission.csv"))
    parser.add_argument("--validation-ids", type=Path, default=None)
    parser.add_argument("--exclude-ids", type=Path, default=None)
    parser.add_argument("--evaluation-ids", type=Path, default=None)
    parser.add_argument("--calibration-artifact", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--grad-accumulation", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--semantic-dim", type=int, default=256)
    parser.add_argument("--attention-heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--head-lr", type=float, default=5e-4)
    parser.add_argument("--encoder-lr", type=float, default=2e-6)
    parser.add_argument("--unfreeze-last-layers", type=int, default=0)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--class-weight", choices=("none", "balanced", "sqrt_balanced"), default="sqrt_balanced")
    parser.add_argument("--focal-gamma", type=float, default=1.0)
    parser.add_argument("--label-smoothing", type=float, default=0.02)
    parser.add_argument("--entailment-weight", type=float, default=0.15)
    parser.add_argument("--group-weight", type=float, default=0.10)
    parser.add_argument("--pair-weight", type=float, default=0.15)
    parser.add_argument("--prototype-weight", type=float, default=0.10)
    parser.add_argument("--keyword-weight", type=float, default=0.02)
    parser.add_argument("--distill-weight", type=float, default=0.05)
    parser.add_argument("--distill-temperature", type=float, default=2.0)
    parser.add_argument("--pair-margin", type=float, default=0.30)
    parser.add_argument("--min-dev-gain", type=float, default=0.008)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--valid-size", type=float, default=0.2)
    parser.add_argument("--precision", choices=("auto", "fp32", "fp16", "bf16"), default="fp16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-steps", type=int, default=100)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    if args.mode == "predict":
        write_submission(args.output_dir, args.data_dir, args.submission_out, args.eval_batch_size)
        return
    if args.mode == "evaluate":
        evaluate_saved(args)
        return
    if args.base_model_dir is None:
        raise ValueError("--base-model-dir is required for training")
    if args.base_head_dir is None:
        raise ValueError("--base-head-dir is required for training")
    if not torch.cuda.is_available():
        raise RuntimeError("Experiment 29 training requires a CUDA GPU")

    samples = load_jsonl(args.data_dir / "train.jsonl", limit=args.limit)
    label_map = load_labels(args.data_dir / "train_labels.csv")
    labels = labels_for_samples(samples, label_map)
    ids = np.asarray([str(sample.get("id", "")) for sample in samples])
    sessions = np.asarray([session_id(sample_id) for sample_id in ids])

    if args.mode == "validate" and args.validation_ids is not None:
        valid_ids = read_id_manifest(args.validation_ids)
        exclude_ids = read_id_manifest(args.exclude_ids)
        unknown = (valid_ids | exclude_ids) - set(ids.tolist())
        if unknown:
            raise ValueError(f"Split manifests contain {len(unknown)} unknown ids; first={next(iter(unknown))}")
        if valid_ids & exclude_ids:
            raise ValueError("validation and exclude manifests overlap")
        valid_mask = np.asarray([sample_id in valid_ids for sample_id in ids])
        excluded_mask = np.asarray([sample_id in exclude_ids for sample_id in ids])
        train_mask = ~(valid_mask | excluded_mask)
        train_index, valid_index = np.flatnonzero(train_mask), np.flatnonzero(valid_mask)
        if not len(train_index) or not len(valid_index):
            raise ValueError("Fixed split produced an empty train or validation partition")
        overlap = set(sessions[train_index]) & set(sessions[valid_index])
        if overlap:
            raise ValueError(f"Fixed split leaks {len(overlap)} sessions; first={next(iter(overlap))}")
        print(
            f"fixed_split train={len(train_index):,} valid={len(valid_index):,} "
            f"excluded={int(excluded_mask.sum()):,}"
        )
    elif args.mode == "validate":
        splitter = GroupShuffleSplit(n_splits=1, test_size=args.valid_size, random_state=args.seed)
        train_index, valid_index = next(splitter.split(samples, labels, groups=sessions))
        print(f"random_group_split train={len(train_index):,} valid={len(valid_index):,}")
    else:
        train_index = np.arange(len(samples))
        valid_index = np.asarray([], dtype=np.int64)

    train_samples = [samples[int(index)] for index in train_index]
    train_labels = labels[train_index]
    valid_samples = [samples[int(index)] for index in valid_index]
    valid_labels = labels[valid_index]

    device = torch.device("cuda")
    base, tokenizer, base_config = load_artifact(args.base_model_dir, torch.device("cpu"))
    head_config = json.loads(
        (args.base_head_dir / "cached_head_config.json").read_text(encoding="utf-8")
    )
    fusion_dim = int(base.classifier[0].normalized_shape[0])
    if int(head_config["fusion_dim"]) != fusion_dim:
        raise ValueError(
            f"Base head fusion_dim={head_config['fusion_dim']} does not match base={fusion_dim}"
        )
    base_head = CachedMacroHead(fusion_dim, float(head_config["dropout"]))
    base_head.load_state_dict(
        load_file(args.base_head_dir / "head.safetensors", device="cpu"), strict=True
    )
    base_class_bias = torch.tensor(head_config["class_bias"], dtype=torch.float32)
    base.to(device)
    base_head.to(device)
    description_embeddings = encode_action_descriptions(base.encoder, tokenizer, device)
    graph_bias, transition_prior, hard_mask = build_action_graph(train_samples, train_labels)
    model = LabelGraphActionClassifier(
        base=base,
        base_head=base_head,
        base_class_bias=base_class_bias,
        base_correction_weight=float(head_config.get("correction_weight", 1.0)),
        description_embeddings=description_embeddings,
        graph_bias=graph_bias,
        transition_prior=transition_prior,
        hard_negative_mask=hard_mask,
        semantic_dim=args.semantic_dim,
        attention_heads=args.attention_heads,
        dropout=args.dropout,
    )
    print(
        f"mode={args.mode} train={len(train_samples):,} valid={len(valid_samples):,} "
        f"base={args.base_model_dir} base_head={args.base_head_dir} "
        f"max_length={args.max_length} semantic_dim={args.semantic_dim}"
    )
    feature_config = base_config["feature_config"]
    train_loader = make_loader(
        train_samples, train_labels, feature_config, tokenizer, args.max_length,
        args.batch_size, True, args.num_workers,
    )
    valid_loader = None
    if valid_samples:
        valid_loader = make_loader(
            valid_samples, valid_labels, feature_config, tokenizer, args.max_length,
            args.eval_batch_size, False, args.num_workers,
        )
    train_model(
        model, tokenizer, base_config, train_loader, valid_loader, train_labels, args, device
    )


if __name__ == "__main__":
    main()
