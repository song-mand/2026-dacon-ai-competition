"""Experiment 30: Field-Aware Action-State Transformer (FAST-30).

The expensive mDeBERTa encoder is shared with the strongest available model-29
checkpoint.  Unlike earlier models that collapse every text field into one CLS
vector, FAST-30 keeps five semantically different token fields separate:
current prompt, prior user messages, prior action names, action arguments, and
action results.  It also models the discrete action/result/argument sequence,
lexical intent signals, session metadata, and the strong model-11 residual
baseline.

Training is split into two efficient stages:
  1. cache: one frozen encoder pass creates field mean/max states and base logits;
  2. train-head: a small field Transformer + 14 action-query attention head is
     trained repeatedly from the cache.

The final artifact still performs one mDeBERTa forward pass at inference and is
fully offline.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, Subset
from transformers import AutoConfig, AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

from mdeberta_06_multimodal import (
    ACTION_GROUPS,
    ACTIONS,
    ACTION_TO_GROUP,
    ACTION_TO_ID,
    ACTION_TO_LABEL,
    LABEL_TO_GROUP,
    ActionDataset,
    MultimodalActionClassifier,
    amp_settings,
    build_feature_config,
    class_weights,
    current_prompt,
    encoder_layers,
    load_jsonl,
    load_labels,
    previous_actions,
    raw_features,
    safe_dict,
    safe_list,
    serialize_text,
    session_id,
    set_seed,
)
from mdeberta_11_cached_reuse import CachedMacroHead


FIELD_NAMES = ("current", "history_user", "history_action", "history_args", "history_result")
FIELD_MARKERS = {
    "[CURRENT]": 1,
    "[HIST_USER]": 2,
    "[HIST_ACTION]": 3,
    "[HIST_ARGS]": 4,
    "[HIST_RESULT]": 5,
}
NUM_FIELDS = len(FIELD_NAMES)
LEXICAL_DIM = 46
RESULT_STATUS_SIZE = 8
ARG_TYPE_SIZE = 9
INSPECT_LABELS = torch.tensor([0, 1, 2, 3], dtype=torch.long)
INSPECT_SET = {0, 1, 2, 3}


ACTION_DESCRIPTIONS = (
    "read_file. Read the contents of a known file path. 정확한 파일을 열어 내용을 읽는다.",
    "grep_search. Search code or text when a symbol or string is known. 문자열이나 심볼의 위치를 검색한다.",
    "list_directory. List immediate entries inside a known directory. 디렉터리 바로 아래 항목을 나열한다.",
    "glob_pattern. Find paths by wildcard, extension, or filename pattern. 와일드카드나 확장자로 경로를 찾는다.",
    "edit_file. Modify an existing file directly. 기존 파일을 직접 수정한다.",
    "write_file. Create or fully write a file. 새 파일을 만들거나 전체 내용을 작성한다.",
    "apply_patch. Apply a localized diff to existing files. 기존 파일에 국소 패치를 적용한다.",
    "run_bash. Execute a general shell command. 일반 셸 명령을 실행한다.",
    "run_tests. Execute tests to verify behavior. 테스트를 실행해 동작을 검증한다.",
    "lint_or_typecheck. Run linting or static type checking. 린트나 정적 타입 검사를 실행한다.",
    "ask_user. Ask for missing information, permission, or a choice. 누락된 정보나 선택을 사용자에게 질문한다.",
    "plan_task. Produce a multi-step plan before implementation. 구현 전에 여러 단계의 계획을 세운다.",
    "web_search. Retrieve current or external web information. 최신 또는 외부 정보를 웹에서 검색한다.",
    "respond_only. Answer directly without using a tool. 도구 없이 직접 답변한다.",
)

CONFUSION_PAIRS = (
    (0, 1), (0, 2), (1, 3), (2, 3),
    (4, 5), (4, 6), (5, 6),
    (7, 8), (7, 9), (8, 9),
    (10, 11), (10, 13), (11, 12), (11, 13),
)


# ------------------------------- data helpers -------------------------------


def ids_digest(ids: Iterable[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


def _contains(pattern: str, text: str) -> float:
    return float(re.search(pattern, text, flags=re.IGNORECASE) is not None)


def _last_user_text(sample: dict[str, Any]) -> str:
    for event in reversed(safe_list(sample.get("history"))):
        if isinstance(event, dict) and event.get("role") == "user":
            return str(event.get("content", ""))
    return ""


def lexical_features(sample: dict[str, Any]) -> np.ndarray:
    """Small deterministic signals that complement subword representations.

    These are inputs, not post-hoc rules: the neural head learns whether and how
    much each signal should matter.  English and Korean phrases are covered.
    """
    prompt = current_prompt(sample)
    prior_user = _last_user_text(sample)
    text = prompt.lower()
    combined = (prompt + "\n" + prior_user).lower()
    meta = safe_dict(sample.get("session_meta"))
    workspace = safe_dict(meta.get("workspace"))
    open_files = [str(x) for x in safe_list(workspace.get("open_files"))]

    values = [
        _contains(r"[/\\]", text),
        _contains(r"\b[\w.-]+\.(?:py|ts|tsx|js|jsx|java|kt|go|rs|md|json|ya?ml|toml|sh|sql|css|html|vue|swift|tf|ipynb)\b", text),
        _contains(r"[*?\[\]]", text),
        _contains(r"[`\"']", text),
        _contains(r"\b(read|open|show|inspect|view|cat)\b|열어|읽어|보여|확인해", combined),
        _contains(r"\b(grep|search|find|locate|occurrence|reference)\b|검색|찾아|어디|참조", combined),
        _contains(r"\b(list|directory|folder|entries|children|tree)\b|목록|디렉터리|폴더|내부", combined),
        _contains(r"\b(glob|wildcard|extension|pattern|matching)\b|와일드카드|확장자|패턴", combined),
        _contains(r"\b(edit|modify|change|fix|update|refactor|rename)\b|수정|고쳐|변경|업데이트", combined),
        _contains(r"\b(create|write|save|generate|new file)\b|작성|생성|새 파일|저장", combined),
        _contains(r"\b(patch|diff|hunk|apply_patch)\b|패치|차이", combined),
        _contains(r"\b(shell|bash|terminal|command|execute|build|start|launch|install)\b|셸|명령|터미널|실행|빌드", combined),
        _contains(r"\b(test|tests|pytest|jest|unittest|spec|verify|regression)\b|테스트|검증", combined),
        _contains(r"\b(lint|typecheck|type-check|mypy|eslint|tsc|static analysis)\b|린트|타입 검사|정적 검사", combined),
        _contains(r"\b(ask|clarify|which|choose|permission|missing info)\b|물어|질문|선택|권한|정보가 필요", combined),
        _contains(r"\b(plan|steps|strategy|roadmap|todo|approach)\b|계획|단계|전략|방안", combined),
        _contains(r"\b(web|internet|online|latest|current|news|documentation|docs)\b|웹|인터넷|최신|문서", combined),
        _contains(r"\b(explain|answer|summarize|summary|tell me|what is|why)\b|설명|답변|요약|뭐야|왜", combined),
        _contains(r"\bfile(s)?\b|파일", combined),
        _contains(r"\b(directory|folder|repo|repository)\b|디렉터리|폴더|저장소", combined),
        _contains(r"\b(symbol|function|class|method|definition|reference|usage|implementation)\b|심볼|함수|클래스|정의|사용처|구현", combined),
        _contains(r"\b(exact|specific|this file|that file|the file)\b|이 파일|그 파일|해당 파일|정확한", combined),
        _contains(r"\b(recursive|recursively|all files|whole project|everywhere)\b|재귀|전체 프로젝트|모든 파일", combined),
        float("?" in prompt),
        _contains(r"\b(quick|quickly|asap|urgent|now)\b|빨리|당장|급해", combined),
        _contains(r"\b(don't|do not|without|avoid|stop)\b|하지 마|말고|없이|중지", combined),
        _contains(r"열어|읽어|내용|보여", combined),
        _contains(r"검색|찾아|어디|참조", combined),
        _contains(r"목록|디렉터리|폴더|나열", combined),
        _contains(r"수정|고쳐|변경|리팩터", combined),
        _contains(r"작성|생성|새로 만들어|저장", combined),
        _contains(r"테스트|검증|돌려", combined),
        _contains(r"설명|답변|요약|알려", combined),
        math.log1p(len(prompt)),
        math.log1p(len(prompt.split())),
        math.log1p(sum(ch.isdigit() for ch in prompt)),
        math.log1p(len(prior_user)),
        math.log1p(len(safe_list(sample.get("history")))),
        math.log1p(len(open_files)),
        float(bool(workspace.get("git_dirty", False))),
        float(str(workspace.get("last_ci_status", "")) == "failed"),
        float(float(meta.get("budget_tokens_remaining", 0) or 0) < 20_000),
        float(int(meta.get("turn_index", 0) or 0) <= 1),
        float(int(meta.get("turn_index", 0) or 0) > 8),
        float(any(Path(path).name.lower() in text for path in open_files if Path(path).name)),
        float(bool(re.search(r"[가-힣]", prompt))),
    ]
    if len(values) != LEXICAL_DIM:
        raise AssertionError(f"Expected {LEXICAL_DIM} lexical features, got {len(values)}")
    return np.asarray(values, dtype=np.float32)


def result_status_id(text: str) -> int:
    value = text.lower()
    if not value:
        return 0
    if re.search(r"\b(fail|failed|error|exception|timeout|denied|not found)\b|실패|오류", value):
        return 2
    if re.search(r"\b(pass|passed|success|succeeded)\b|통과|성공", value):
        return 3
    if re.search(r"\b(match|matches|found|occurrence|listed|read|lines?)\b|검색|발견|목록|읽", value):
        return 4
    if re.search(r"\b(patch|patched|wrote|written|created|modified|updated)\b|패치|작성|생성|수정", value):
        return 5
    if re.search(r"\b(ok|done|complete|completed)\b|완료", value):
        return 1
    return 6


def arg_type_id(args: Any) -> int:
    if not isinstance(args, dict) or not args:
        return 0
    keys = set(str(k) for k in args)
    if "path" in keys:
        return 1
    if keys & {"pattern", "scope", "target_symbol"}:
        return 2
    if "cmd" in keys:
        return 3
    if "target" in keys:
        return 4
    if "n_files" in keys:
        return 5
    if keys & {"question", "query", "goal"}:
        return 6
    if len(keys) > 1:
        return 7
    return 8


def structured_action_events(sample: dict[str, Any], max_actions: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    events = [
        event for event in safe_list(sample.get("history"))
        if isinstance(event, dict) and event.get("role") == "assistant_action"
    ][-max_actions:]
    action_ids = np.zeros(max_actions, dtype=np.int64)
    result_ids = np.zeros(max_actions, dtype=np.int64)
    arg_ids = np.zeros(max_actions, dtype=np.int64)
    for index, event in enumerate(events):
        action_ids[index] = ACTION_TO_ID.get(str(event.get("name", "")), 0)
        result_ids[index] = result_status_id(str(event.get("result_summary", "")))
        arg_ids[index] = arg_type_id(event.get("args"))
    return action_ids, result_ids, arg_ids


class FieldAwareDataset(ActionDataset):
    def __getitem__(self, index: int) -> dict[str, Any]:
        item = super().__getitem__(index)
        sample = self.samples[index]
        action_ids, result_ids, arg_ids = structured_action_events(
            sample, int(self.config["max_actions"])
        )
        item.update(
            event_actions=action_ids,
            event_results=result_ids,
            event_args=arg_ids,
            lexical=lexical_features(sample),
        )
        return item


def marker_token_ids(tokenizer: Any) -> dict[int, int]:
    result: dict[int, int] = {}
    for marker, field_id in FIELD_MARKERS.items():
        token_id = int(tokenizer.convert_tokens_to_ids(marker))
        if token_id < 0 or token_id == int(tokenizer.unk_token_id):
            raise ValueError(f"Tokenizer is missing required field marker: {marker}")
        result[token_id] = field_id
    return result


def make_field_collate(tokenizer: Any, max_length: int):
    marker_ids = marker_token_ids(tokenizer)

    def collate(items: list[dict[str, Any]]) -> dict[str, Any]:
        encoded = tokenizer(
            [item["text"] for item in items],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"]
        attention_mask = encoded["attention_mask"]
        field_ids = torch.zeros_like(input_ids)
        for row in range(input_ids.shape[0]):
            active = 0
            for column in range(input_ids.shape[1]):
                if attention_mask[row, column].item() == 0:
                    break
                token = int(input_ids[row, column].item())
                if token in marker_ids:
                    active = marker_ids[token]
                field_ids[row, column] = active
        batch: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "field_ids": field_ids,
            "categorical": torch.tensor([x["categorical"] for x in items], dtype=torch.long),
            "numeric": torch.tensor(np.stack([x["numeric"] for x in items]), dtype=torch.float32),
            "action_sequence": torch.tensor(np.stack([x["action_sequence"] for x in items]), dtype=torch.long),
            "event_actions": torch.tensor(np.stack([x["event_actions"] for x in items]), dtype=torch.long),
            "event_results": torch.tensor(np.stack([x["event_results"] for x in items]), dtype=torch.long),
            "event_args": torch.tensor(np.stack([x["event_args"] for x in items]), dtype=torch.long),
            "lexical": torch.tensor(np.stack([x["lexical"] for x in items]), dtype=torch.float32),
            "ids": [x["id"] for x in items],
        }
        if "token_type_ids" in encoded:
            batch["token_type_ids"] = encoded["token_type_ids"]
        if "label" in items[0]:
            batch["labels"] = torch.tensor([x["label"] for x in items], dtype=torch.long)
        return batch

    return collate


def to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value for key, value in batch.items()}


# ------------------------------ model modules -------------------------------


class FieldAwareHead(nn.Module):
    def __init__(
        self,
        fusion_dim: int,
        description_embeddings: torch.Tensor,
        max_actions: int,
        semantic_dim: int = 256,
        heads: int = 4,
        layers: int = 2,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.semantic_dim = semantic_dim
        self.max_actions = max_actions
        self.register_buffer("description_embeddings", description_embeddings.float())
        self.register_buffer("transition_prior", torch.zeros(len(ACTIONS) + 1, len(ACTIONS)))
        self.register_buffer("calibration_bias", torch.zeros(len(ACTIONS)))
        self.register_buffer(
            "label_to_group",
            torch.tensor([ACTION_TO_GROUP[action] for action in ACTIONS], dtype=torch.long),
        )

        self.field_projectors = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(1536), nn.Linear(1536, semantic_dim), nn.GELU())
            for _ in range(NUM_FIELDS)
        )
        self.field_missing = nn.Parameter(torch.zeros(NUM_FIELDS, semantic_dim))
        nn.init.normal_(self.field_missing, std=0.02)

        event_dim = 64
        self.event_action_embedding = nn.Embedding(len(ACTIONS) + 1, event_dim, padding_idx=0)
        self.event_result_embedding = nn.Embedding(RESULT_STATUS_SIZE, event_dim, padding_idx=0)
        self.event_arg_embedding = nn.Embedding(ARG_TYPE_SIZE, event_dim, padding_idx=0)
        self.event_position = nn.Embedding(max_actions, event_dim)
        event_layer = nn.TransformerEncoderLayer(
            d_model=event_dim,
            nhead=4,
            dim_feedforward=192,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.event_encoder = nn.TransformerEncoder(event_layer, num_layers=1)
        self.event_projection = nn.Sequential(nn.LayerNorm(event_dim * 2), nn.Linear(event_dim * 2, semantic_dim), nn.GELU())
        self.lexical_mlp = nn.Sequential(
            nn.LayerNorm(LEXICAL_DIM), nn.Linear(LEXICAL_DIM, 128), nn.GELU(), nn.Dropout(dropout), nn.Linear(128, semantic_dim)
        )
        self.fusion_projection = nn.Sequential(nn.LayerNorm(fusion_dim), nn.Linear(fusion_dim, semantic_dim), nn.GELU())

        self.state_type = nn.Embedding(NUM_FIELDS + 3, semantic_dim)
        state_layer = nn.TransformerEncoderLayer(
            d_model=semantic_dim,
            nhead=heads,
            dim_feedforward=semantic_dim * 3,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.state_encoder = nn.TransformerEncoder(state_layer, num_layers=layers)
        self.global_query = nn.Parameter(torch.zeros(1, 1, semantic_dim))
        nn.init.normal_(self.global_query, std=0.02)
        self.global_attention = nn.MultiheadAttention(semantic_dim, heads, dropout=dropout, batch_first=True)
        self.global_norm = nn.LayerNorm(semantic_dim)

        hidden_size = int(description_embeddings.shape[1])
        self.description_projection = nn.Linear(hidden_size, semantic_dim, bias=False)
        nn.init.orthogonal_(self.description_projection.weight)
        self.learned_action = nn.Parameter(torch.zeros(len(ACTIONS), semantic_dim))
        nn.init.normal_(self.learned_action, std=0.015)
        self.query_modulation = nn.Linear(semantic_dim, semantic_dim)
        self.action_attention = nn.MultiheadAttention(semantic_dim, heads, dropout=dropout, batch_first=True)
        self.action_norm = nn.LayerNorm(semantic_dim)
        self.score_head = nn.Sequential(
            nn.LayerNorm(semantic_dim * 4),
            nn.Linear(semantic_dim * 4, semantic_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(semantic_dim, 1),
        )
        nn.init.zeros_(self.score_head[-1].weight)
        nn.init.zeros_(self.score_head[-1].bias)

        inspect_dim = semantic_dim * 5
        self.inspect_head = nn.Sequential(
            nn.LayerNorm(inspect_dim), nn.Linear(inspect_dim, semantic_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(semantic_dim, 4)
        )
        nn.init.zeros_(self.inspect_head[-1].weight)
        nn.init.zeros_(self.inspect_head[-1].bias)
        self.lexical_head = nn.Sequential(nn.LayerNorm(LEXICAL_DIM), nn.Linear(LEXICAL_DIM, len(ACTIONS)))
        nn.init.zeros_(self.lexical_head[-1].weight)
        nn.init.zeros_(self.lexical_head[-1].bias)
        self.group_head = nn.Sequential(
            nn.LayerNorm(semantic_dim), nn.Linear(semantic_dim, 128), nn.GELU(), nn.Dropout(dropout), nn.Linear(128, len(ACTION_GROUPS))
        )

        self.residual_gate = nn.Parameter(torch.full((len(ACTIONS),), -1.5))
        self.inspect_gate = nn.Parameter(torch.full((4,), -1.5))
        self.lexical_gate = nn.Parameter(torch.tensor(-3.0))
        self.group_gate = nn.Parameter(torch.tensor(-3.5))
        self.transition_gate = nn.Parameter(torch.tensor(-3.5))

    def set_transition_prior(self, prior: torch.Tensor) -> None:
        if prior.shape != self.transition_prior.shape:
            raise ValueError(f"Bad transition prior shape: {tuple(prior.shape)}")
        self.transition_prior.copy_(prior.to(self.transition_prior))

    def set_calibration_bias(self, bias: np.ndarray | torch.Tensor) -> None:
        value = torch.as_tensor(bias, dtype=self.calibration_bias.dtype, device=self.calibration_bias.device)
        if value.shape != self.calibration_bias.shape:
            raise ValueError(f"Bad calibration bias shape: {tuple(value.shape)}")
        self.calibration_bias.copy_(value)

    def _event_vector(
        self,
        event_actions: torch.Tensor,
        event_results: torch.Tensor,
        event_args: torch.Tensor,
    ) -> torch.Tensor:
        positions = torch.arange(event_actions.shape[1], device=event_actions.device).unsqueeze(0)
        states = (
            self.event_action_embedding(event_actions)
            + self.event_result_embedding(event_results)
            + self.event_arg_embedding(event_args)
            + self.event_position(positions)
        )
        padding = event_actions.eq(0)
        safe_padding = padding.clone()
        safe_padding[safe_padding.all(dim=1), 0] = False
        states = self.event_encoder(states, src_key_padding_mask=safe_padding)
        valid = (~padding).unsqueeze(-1).to(states.dtype)
        mean = (states * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
        last_pos = torch.where(~padding, positions, -1).max(dim=1).values
        safe_pos = last_pos.clamp_min(0).view(-1, 1, 1).expand(-1, 1, states.shape[-1])
        last = states.gather(1, safe_pos).squeeze(1)
        last = torch.where(last_pos[:, None].ge(0), last, torch.zeros_like(last))
        return self.event_projection(torch.cat((mean, last), dim=-1))

    def forward(
        self,
        field_stats: torch.Tensor,
        field_present: torch.Tensor,
        base_fusion: torch.Tensor,
        base_logits: torch.Tensor,
        event_actions: torch.Tensor,
        event_results: torch.Tensor,
        event_args: torch.Tensor,
        lexical: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        field_vectors = []
        for index, projector in enumerate(self.field_projectors):
            projected = projector(field_stats[:, index])
            present = field_present[:, index].unsqueeze(-1)
            missing = self.field_missing[index].view(1, -1).expand_as(projected)
            field_vectors.append(torch.where(present, projected, missing))
        event_vector = self._event_vector(event_actions, event_results, event_args)
        lexical_vector = self.lexical_mlp(lexical)
        fusion_vector = self.fusion_projection(base_fusion)
        state_tokens = torch.stack(field_vectors + [event_vector, lexical_vector, fusion_vector], dim=1)
        types = torch.arange(state_tokens.shape[1], device=state_tokens.device).unsqueeze(0)
        state_tokens = self.state_encoder(state_tokens + self.state_type(types))

        global_query = self.global_query.expand(state_tokens.shape[0], -1, -1)
        global_update, _ = self.global_attention(global_query, state_tokens, state_tokens, need_weights=False)
        global_state = self.global_norm(global_query + global_update).squeeze(1)

        base_queries = self.description_projection(self.description_embeddings) + self.learned_action
        modulation = 0.12 * torch.tanh(self.query_modulation(global_state)).unsqueeze(1)
        queries = F.normalize(base_queries.unsqueeze(0) + modulation, dim=-1)
        context, attention = self.action_attention(queries, state_tokens, state_tokens, need_weights=True, average_attn_weights=True)
        context = self.action_norm(queries + context)
        global_expanded = global_state.unsqueeze(1).expand(-1, len(ACTIONS), -1)
        score_features = torch.cat((queries, context, queries * context, global_expanded), dim=-1)
        residual = self.score_head(score_features).squeeze(-1)
        residual = residual - residual.mean(dim=-1, keepdim=True)

        # Dedicated inspection representation: current, user history, args, result, event state.
        inspect_features = torch.cat(
            (state_tokens[:, 0], state_tokens[:, 1], state_tokens[:, 3], state_tokens[:, 4], state_tokens[:, 5]), dim=-1
        )
        inspect_logits = self.inspect_head(inspect_features)
        inspect_logits = inspect_logits - inspect_logits.mean(dim=-1, keepdim=True)
        lexical_logits = self.lexical_head(lexical)
        lexical_logits = lexical_logits - lexical_logits.mean(dim=-1, keepdim=True)
        group_logits = self.group_head(global_state)
        group_prior = group_logits[:, self.label_to_group]
        group_prior = group_prior - group_prior.mean(dim=-1, keepdim=True)

        positions = torch.arange(event_actions.shape[1], device=event_actions.device).unsqueeze(0)
        last_pos = torch.where(event_actions.ne(0), positions, -1).max(dim=1).values
        safe_pos = last_pos.clamp_min(0).unsqueeze(1)
        last_action = event_actions.gather(1, safe_pos).squeeze(1)
        last_action = torch.where(last_pos.ge(0), last_action, torch.zeros_like(last_action))
        transition_logits = self.transition_prior[last_action]

        logits = base_logits + torch.sigmoid(self.residual_gate).unsqueeze(0) * residual
        logits = logits + torch.sigmoid(self.lexical_gate) * lexical_logits
        logits = logits + torch.sigmoid(self.group_gate) * group_prior
        logits = logits + torch.sigmoid(self.transition_gate) * transition_logits
        inspect_addition = torch.sigmoid(self.inspect_gate).unsqueeze(0) * inspect_logits
        logits = logits.clone()
        logits[:, :4] = logits[:, :4] + inspect_addition
        logits = logits + self.calibration_bias.unsqueeze(0)
        return {
            "logits": logits,
            "base_logits": base_logits,
            "group_logits": group_logits,
            "inspect_logits": inspect_logits,
            "residual_logits": residual,
            "attention": attention,
        }


class FieldAwareActionModel(nn.Module):
    def __init__(
        self,
        base: MultimodalActionClassifier,
        base_head: CachedMacroHead,
        base_class_bias: torch.Tensor,
        base_correction_weight: float,
        head: FieldAwareHead,
    ) -> None:
        super().__init__()
        self.base = base
        self.base_head = base_head
        self.head = head
        self.register_buffer("base_class_bias", base_class_bias.float())
        self.register_buffer("base_correction_weight", torch.tensor(float(base_correction_weight)))

    def extract_fixed_features(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        field_ids: torch.Tensor,
        categorical: torch.Tensor,
        numeric: torch.Tensor,
        action_sequence: torch.Tensor,
        token_type_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        kwargs: dict[str, torch.Tensor] = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids
        token_states = self.base.encoder(**kwargs).last_hidden_state

        categorical_vector = torch.cat(
            [embedding(categorical[:, index]) for index, embedding in enumerate(self.base.categorical_embeddings)], dim=-1
        )
        numeric_vector = self.base.numeric_mlp(numeric)
        positions = torch.arange(action_sequence.shape[1], device=action_sequence.device).unsqueeze(0)
        action_states = self.base.action_embedding(action_sequence) + self.base.action_position(positions)
        original_padding = action_sequence.eq(0)
        safe_padding = original_padding.clone()
        safe_padding[safe_padding.all(dim=1), 0] = False
        action_states = self.base.action_encoder(action_states, src_key_padding_mask=safe_padding)
        valid_actions = (~original_padding).unsqueeze(-1).to(action_states.dtype)
        action_vector = (action_states * valid_actions).sum(dim=1) / valid_actions.sum(dim=1).clamp_min(1.0)
        base_fusion = torch.cat((token_states[:, 0], categorical_vector, numeric_vector, action_vector), dim=-1)
        raw_base_logits = self.base.classifier(base_fusion)
        macro_logits = self.base_head(base_fusion, raw_base_logits)["logits"]
        base_logits = raw_base_logits + self.base_correction_weight * (macro_logits - raw_base_logits)
        base_logits = base_logits + self.base_class_bias.unsqueeze(0)

        stats = []
        present_rows = []
        for field in range(1, NUM_FIELDS + 1):
            mask = field_ids.eq(field) & attention_mask.bool()
            present = mask.any(dim=1)
            weight = mask.unsqueeze(-1).to(token_states.dtype)
            mean = (token_states * weight).sum(dim=1) / weight.sum(dim=1).clamp_min(1.0)
            masked = token_states.masked_fill(~mask.unsqueeze(-1), -1e4)
            maximum = masked.max(dim=1).values
            maximum = torch.where(present.unsqueeze(-1), maximum, torch.zeros_like(maximum))
            stats.append(torch.cat((mean, maximum), dim=-1))
            present_rows.append(present)
        field_stats = torch.stack(stats, dim=1)
        field_present = torch.stack(present_rows, dim=1)
        return field_stats, field_present, base_fusion, base_logits

    def forward(self, **batch: torch.Tensor) -> dict[str, torch.Tensor]:
        fixed = self.extract_fixed_features(
            batch["input_ids"], batch["attention_mask"], batch["field_ids"],
            batch["categorical"], batch["numeric"], batch["action_sequence"],
            batch.get("token_type_ids"),
        )
        return self.head(
            *fixed,
            batch["event_actions"], batch["event_results"], batch["event_args"], batch["lexical"],
        )


# ------------------------- initialization and artifacts ----------------------


def build_model_from_model29(init_dir: Path, device: torch.device) -> tuple[FieldAwareActionModel, Any, dict[str, Any]]:
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    config = json.loads((init_dir / "label_graph_config.json").read_text(encoding="utf-8"))
    feature_config = config["feature_config"]
    tokenizer = AutoTokenizer.from_pretrained(init_dir / "tokenizer", local_files_only=True, use_fast=True)
    encoder_config = AutoConfig.from_pretrained(init_dir / "encoder_config", local_files_only=True)
    encoder = AutoModel.from_config(encoder_config, trust_remote_code=False)
    base = MultimodalActionClassifier(
        encoder=encoder,
        categorical_sizes=feature_config["categorical_sizes"],
        categorical_dims=feature_config["categorical_dims"],
        num_numeric=len(feature_config["numeric_mean"]),
        max_actions=int(feature_config["max_actions"]),
        dropout=float(config.get("base_dropout", 0.2)),
        use_group_head=bool(config.get("base_use_group_head", True)),
    )
    fusion_dim = int(base.classifier[0].normalized_shape[0])
    base_head = CachedMacroHead(fusion_dim, dropout=float(config.get("base_head_dropout", 0.2)))
    state = load_file(init_dir / "model.safetensors", device="cpu")
    base_state = {key.removeprefix("base."): value for key, value in state.items() if key.startswith("base.")}
    head_state = {key.removeprefix("base_head."): value for key, value in state.items() if key.startswith("base_head.")}
    base.load_state_dict(base_state, strict=True)
    base_head.load_state_dict(head_state, strict=True)
    descriptions = state.get("description_embeddings")
    if descriptions is None:
        raise ValueError("model-29 checkpoint lacks description_embeddings")
    field_head = FieldAwareHead(
        fusion_dim=fusion_dim,
        description_embeddings=descriptions,
        max_actions=int(feature_config["max_actions"]),
    )
    model = FieldAwareActionModel(
        base=base,
        base_head=base_head,
        base_class_bias=state.get("base_class_bias", torch.zeros(len(ACTIONS))),
        base_correction_weight=float(state.get("base_correction_weight", torch.tensor(1.0)).item()),
        head=field_head,
    )
    del state, base_state, head_state, descriptions
    if device.type == "cuda":
        model = model.to(device=device, dtype=torch.float16)
    else:
        model = model.to(device=device, dtype=torch.float32)
    model.eval()
    return model, tokenizer, config


def save_model30_artifact(
    model: FieldAwareActionModel,
    tokenizer: Any,
    init_config: dict[str, Any],
    output_dir: Path,
    max_length: int,
    metrics: dict[str, Any],
    training: dict[str, Any],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(output_dir / "tokenizer")
    model.base.encoder.config.save_pretrained(output_dir / "encoder_config")
    config = {
        "experiment": "30_field_aware_action_state_transformer",
        "actions": list(ACTIONS),
        "field_names": list(FIELD_NAMES),
        "action_descriptions": list(ACTION_DESCRIPTIONS),
        "feature_config": init_config["feature_config"],
        "max_length": int(max_length),
        "base_dropout": float(init_config.get("base_dropout", 0.2)),
        "base_use_group_head": bool(init_config.get("base_use_group_head", True)),
        "base_head_dropout": float(init_config.get("base_head_dropout", 0.2)),
        "semantic_dim": int(model.head.semantic_dim),
        "lexical_dim": LEXICAL_DIM,
        "metrics": metrics,
        "training": training,
        "state_dtype": "float16",
    }
    (output_dir / "model30_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    state: dict[str, torch.Tensor] = {}
    for name, tensor in model.state_dict().items():
        value = tensor.detach().cpu()
        if value.is_floating_point():
            value = value.to(torch.float16)
        state[name] = value.contiguous()
    save_file(state, output_dir / "model.safetensors")
    print(f"model30_artifact_saved={output_dir}")


def load_model30_artifact(model_dir: Path, device: torch.device) -> tuple[FieldAwareActionModel, Any, dict[str, Any]]:
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    config = json.loads((model_dir / "model30_config.json").read_text(encoding="utf-8"))
    feature_config = config["feature_config"]
    tokenizer = AutoTokenizer.from_pretrained(model_dir / "tokenizer", local_files_only=True, use_fast=True)
    encoder_config = AutoConfig.from_pretrained(model_dir / "encoder_config", local_files_only=True)
    encoder = AutoModel.from_config(encoder_config, trust_remote_code=False)
    base = MultimodalActionClassifier(
        encoder=encoder,
        categorical_sizes=feature_config["categorical_sizes"],
        categorical_dims=feature_config["categorical_dims"],
        num_numeric=len(feature_config["numeric_mean"]),
        max_actions=int(feature_config["max_actions"]),
        dropout=float(config.get("base_dropout", 0.2)),
        use_group_head=bool(config.get("base_use_group_head", True)),
    )
    fusion_dim = int(base.classifier[0].normalized_shape[0])
    base_head = CachedMacroHead(fusion_dim, dropout=float(config.get("base_head_dropout", 0.2)))
    dummy_description = torch.zeros(len(ACTIONS), int(encoder_config.hidden_size))
    field_head = FieldAwareHead(
        fusion_dim=fusion_dim,
        description_embeddings=dummy_description,
        max_actions=int(feature_config["max_actions"]),
        semantic_dim=int(config.get("semantic_dim", 256)),
    )
    model = FieldAwareActionModel(base, base_head, torch.zeros(len(ACTIONS)), 1.0, field_head)
    state = load_file(model_dir / "model.safetensors", device="cpu")
    model.load_state_dict(state, strict=True)
    del state
    if device.type == "cuda":
        model = model.to(device=device, dtype=torch.float16)
    else:
        model = model.to(device=device, dtype=torch.float32)
    model.eval()
    return model, tokenizer, config


# ------------------------------- cache stage --------------------------------


@torch.no_grad()
def extract_cache(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        print("WARNING: cache extraction on CPU will be slow")
    model, tokenizer, init_config = build_model_from_model29(args.init_model29, device)
    samples = load_jsonl(args.data_dir / "train.jsonl", limit=args.limit)
    label_map = load_labels(args.data_dir / "train_labels.csv")
    labels = np.asarray([ACTION_TO_LABEL[label_map[str(x.get("id", ""))]] for x in samples], dtype=np.int64)
    dataset = FieldAwareDataset(samples, labels, init_config["feature_config"])
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=make_field_collate(tokenizer, args.max_length),
    )
    use_amp, amp_dtype = amp_settings(device, args.precision)
    fields: list[torch.Tensor] = []
    present: list[torch.Tensor] = []
    fusion: list[torch.Tensor] = []
    logits: list[torch.Tensor] = []
    event_actions: list[torch.Tensor] = []
    event_results: list[torch.Tensor] = []
    event_args: list[torch.Tensor] = []
    lexical_rows: list[torch.Tensor] = []
    label_rows: list[torch.Tensor] = []
    started = time.monotonic()
    for step, batch in enumerate(loader, start=1):
        batch = to_device(batch, device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            fixed = model.extract_fixed_features(
                batch["input_ids"], batch["attention_mask"], batch["field_ids"],
                batch["categorical"], batch["numeric"], batch["action_sequence"],
                batch.get("token_type_ids"),
            )
        fields.append(fixed[0].to(device="cpu", dtype=torch.float16))
        present.append(fixed[1].cpu())
        fusion.append(fixed[2].to(device="cpu", dtype=torch.float16))
        logits.append(fixed[3].to(device="cpu", dtype=torch.float16))
        event_actions.append(batch["event_actions"].cpu().to(torch.int16))
        event_results.append(batch["event_results"].cpu().to(torch.int16))
        event_args.append(batch["event_args"].cpu().to(torch.int16))
        lexical_rows.append(batch["lexical"].cpu().to(torch.float16))
        label_rows.append(batch["labels"].cpu())
        if step % args.log_steps == 0 or step == len(loader):
            elapsed = time.monotonic() - started
            eta = elapsed / step * (len(loader) - step)
            print(f"cache_step={step}/{len(loader)} elapsed_min={elapsed/60:.1f} eta_min={eta/60:.1f}")
    tensors = {
        "field_stats": torch.cat(fields).contiguous(),
        "field_present": torch.cat(present).to(torch.bool).contiguous(),
        "base_fusion": torch.cat(fusion).contiguous(),
        "base_logits": torch.cat(logits).contiguous(),
        "event_actions": torch.cat(event_actions).contiguous(),
        "event_results": torch.cat(event_results).contiguous(),
        "event_args": torch.cat(event_args).contiguous(),
        "lexical": torch.cat(lexical_rows).contiguous(),
        "labels": torch.cat(label_rows).to(torch.int64).contiguous(),
    }
    args.cache_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, args.cache_path)
    ids = [str(x.get("id", "")) for x in samples]
    metadata = {
        "rows": len(samples),
        "ids": ids,
        "ids_sha256": ids_digest(ids),
        "init_model29": str(args.init_model29),
        "max_length": args.max_length,
        "field_stats_shape": list(tensors["field_stats"].shape),
        "cache_bytes": args.cache_path.stat().st_size,
    }
    args.cache_path.with_suffix(".json").write_text(json.dumps(metadata, ensure_ascii=False), encoding="utf-8")
    print(f"cache_saved={args.cache_path} rows={len(samples):,} size_gb={args.cache_path.stat().st_size/1e9:.3f}")


class CacheDataset(Dataset):
    def __init__(self, tensors: dict[str, torch.Tensor]) -> None:
        self.tensors = tensors
        self.length = int(tensors["labels"].shape[0])

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {key: value[index] for key, value in self.tensors.items()}


def cache_collate(rows: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    return {key: torch.stack([row[key] for row in rows]) for key in rows[0]}


def build_transition_prior(event_actions: torch.Tensor, labels: torch.Tensor, indices: np.ndarray) -> torch.Tensor:
    counts = np.full((len(ACTIONS) + 1, len(ACTIONS)), 0.75, dtype=np.float64)
    for index in indices:
        actions = event_actions[int(index)].long()
        nonzero = actions[actions.ne(0)]
        previous = int(nonzero[-1].item()) if len(nonzero) else 0
        counts[previous, int(labels[int(index)].item())] += 1.0
    probabilities = counts / counts.sum(axis=1, keepdims=True)
    values = np.log(probabilities + 1e-12)
    values -= values.mean(axis=1, keepdims=True)
    return torch.tensor(np.clip(values, -5.0, 5.0), dtype=torch.float32)


def macro_f1(labels: np.ndarray, logits: np.ndarray) -> float:
    return float(f1_score(labels, logits.argmax(axis=1), average="macro", labels=list(range(len(ACTIONS))), zero_division=0))


def tune_class_bias(labels: np.ndarray, logits: np.ndarray) -> tuple[np.ndarray, float]:
    bias = np.zeros(len(ACTIONS), dtype=np.float32)
    best = macro_f1(labels, logits)
    for step in (0.20, 0.10, 0.05):
        improved = True
        passes = 0
        while improved and passes < 2:
            improved = False
            passes += 1
            for cls in range(len(ACTIONS)):
                local_bias = bias[cls]
                local_score = best
                for delta in (-step, step):
                    candidate = bias.copy()
                    candidate[cls] = np.clip(candidate[cls] + delta, -0.8, 0.8)
                    score = macro_f1(labels, logits + candidate)
                    if score > local_score + 1e-8:
                        local_score = score
                        local_bias = candidate[cls]
                if local_score > best + 1e-8:
                    bias[cls] = local_bias
                    best = local_score
                    improved = True
    bias -= bias.mean()
    return bias, best


def focal_loss(logits: torch.Tensor, labels: torch.Tensor, weights: torch.Tensor | None, gamma: float, smoothing: float) -> torch.Tensor:
    ce = F.cross_entropy(logits, labels, reduction="none", label_smoothing=smoothing)
    probability = torch.softmax(logits, dim=-1).gather(1, labels[:, None]).squeeze(1)
    loss = ce * (1.0 - probability).pow(gamma)
    if weights is not None:
        sample_weight = weights[labels]
        return (loss * sample_weight).sum() / sample_weight.sum().clamp_min(1e-8)
    return loss.mean()


def confusion_margin_loss(logits: torch.Tensor, labels: torch.Tensor, margin: float = 0.35) -> torch.Tensor:
    rows = []
    for left, right in CONFUSION_PAIRS:
        mask_left = labels.eq(left)
        if mask_left.any():
            rows.append(F.relu(margin - logits[mask_left, left] + logits[mask_left, right]))
        mask_right = labels.eq(right)
        if mask_right.any():
            rows.append(F.relu(margin - logits[mask_right, right] + logits[mask_right, left]))
    return torch.cat(rows).mean() if rows else logits.new_zeros(())


def head_batch_to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    result = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
    for key in ("event_actions", "event_results", "event_args", "labels"):
        result[key] = result[key].long()
    result["field_present"] = result["field_present"].bool()
    float_dtype = torch.float16 if device.type == "cuda" else torch.float32
    for key in ("field_stats", "base_fusion", "base_logits", "lexical"):
        result[key] = result[key].to(dtype=float_dtype)
    return result


def head_forward(head: FieldAwareHead, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return head(
        batch["field_stats"], batch["field_present"], batch["base_fusion"], batch["base_logits"],
        batch["event_actions"], batch["event_results"], batch["event_args"], batch["lexical"],
    )


@torch.no_grad()
def evaluate_head(head: FieldAwareHead, loader: DataLoader, device: torch.device, use_amp: bool, amp_dtype: torch.dtype) -> tuple[dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
    head.eval()
    labels: list[np.ndarray] = []
    logits: list[np.ndarray] = []
    base_logits: list[np.ndarray] = []
    for batch in loader:
        batch = head_batch_to_device(batch, device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            output = head_forward(head, batch)
        labels.append(batch["labels"].cpu().numpy())
        logits.append(output["logits"].float().cpu().numpy())
        base_logits.append(output["base_logits"].float().cpu().numpy())
    y = np.concatenate(labels)
    z = np.concatenate(logits)
    b = np.concatenate(base_logits)
    return {
        "accuracy": float(accuracy_score(y, z.argmax(1))),
        "macro_f1": macro_f1(y, z),
        "base_macro_f1": macro_f1(y, b),
    }, y, z, b


def split_indices(ids: list[str], labels: np.ndarray, valid_size: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    groups = np.asarray([session_id(value) for value in ids])
    n_splits = max(2, int(round(1.0 / valid_size)))
    try:
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        train_idx, valid_idx = next(splitter.split(np.zeros(len(labels)), labels, groups))
    except Exception:
        splitter = GroupShuffleSplit(n_splits=1, test_size=valid_size, random_state=seed)
        train_idx, valid_idx = next(splitter.split(np.zeros(len(labels)), labels, groups))
    overlap = set(groups[train_idx]) & set(groups[valid_idx])
    if overlap:
        raise RuntimeError(f"Session leakage in split: {len(overlap)} groups")
    return np.asarray(train_idx), np.asarray(valid_idx)


def train_head(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    cache = load_file(args.cache_path, device="cpu")
    metadata = json.loads(args.cache_path.with_suffix(".json").read_text(encoding="utf-8"))
    ids = [str(value) for value in metadata["ids"]]
    labels_np = cache["labels"].numpy().astype(np.int64)
    if len(ids) != len(labels_np) or ids_digest(ids) != metadata["ids_sha256"]:
        raise ValueError("Cache id metadata does not match tensors")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    init_model, tokenizer, init_config = build_model_from_model29(args.init_model29, torch.device("cpu"))
    head = init_model.head
    # The cache already contains every frozen-backbone output needed by the
    # trainable head. Release the >500 MB encoder immediately during head fit.
    del init_model.base, init_model.base_head
    del init_model
    if args.mode == "validate":
        train_idx, valid_idx = split_indices(ids, labels_np, args.valid_size, args.seed)
    else:
        train_idx = np.arange(len(ids))
        valid_idx = np.asarray([], dtype=np.int64)
    head.set_transition_prior(build_transition_prior(cache["event_actions"], cache["labels"], train_idx))
    calibration_source: dict[str, Any] | None = None
    final_calibration_bias = np.zeros(len(ACTIONS), dtype=np.float32)
    if args.calibration_config is not None:
        calibration_source = json.loads(args.calibration_config.read_text(encoding="utf-8"))
        final_calibration_bias = np.asarray(
            calibration_source.get("metrics", {}).get("class_bias", np.zeros(len(ACTIONS))),
            dtype=np.float32,
        )
    # Calibration is fitted on validation predictions and must never influence
    # gradient updates. Keep it zero for the entire optimization stage.
    head.set_calibration_bias(np.zeros(len(ACTIONS), dtype=np.float32))

    # Keep master weights in FP32. Autocast still uses Tensor Cores for the
    # matrix operations, while AdamW states and normalization remain stable.
    head = head.to(device=device, dtype=torch.float32)
    dataset = CacheDataset(cache)
    train_loader = DataLoader(
        Subset(dataset, train_idx.tolist()), batch_size=args.head_batch_size, shuffle=True,
        num_workers=0, pin_memory=device.type == "cuda", collate_fn=cache_collate,
    )
    valid_loader = None
    if len(valid_idx):
        valid_loader = DataLoader(
            Subset(dataset, valid_idx.tolist()), batch_size=args.head_eval_batch_size, shuffle=False,
            num_workers=0, pin_memory=device.type == "cuda", collate_fn=cache_collate,
        )
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.head_lr, weight_decay=args.weight_decay)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, int(total_steps * args.warmup_ratio), total_steps
    )
    use_amp, amp_dtype = amp_settings(device, args.precision)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)
    label_tensor = torch.tensor(labels_np[train_idx], dtype=torch.long)
    weights = class_weights(label_tensor.numpy(), args.class_weight)
    if weights is not None:
        weights = weights.to(device)

    best_score = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    best_bias = np.zeros(len(ACTIONS), dtype=np.float32)
    best_epoch = 0
    stale = 0
    started = time.monotonic()
    for epoch in range(1, args.epochs + 1):
        head.train()
        running = 0.0
        for step, batch in enumerate(train_loader, start=1):
            batch = head_batch_to_device(batch, device)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                output = head_forward(head, batch)
                action_loss = focal_loss(output["logits"], batch["labels"], weights, args.focal_gamma, args.label_smoothing)
                group_labels = LABEL_TO_GROUP.to(device)[batch["labels"]]
                group_loss = F.cross_entropy(output["group_logits"], group_labels, label_smoothing=args.label_smoothing)
                inspect_mask = batch["labels"].lt(4)
                inspect_loss = (
                    F.cross_entropy(output["inspect_logits"][inspect_mask], batch["labels"][inspect_mask], label_smoothing=args.label_smoothing)
                    if inspect_mask.any() else output["logits"].new_zeros(())
                )
                margin_loss = confusion_margin_loss(output["logits"], batch["labels"], args.margin)
                base_probability = torch.softmax(output["base_logits"].detach().float(), dim=-1)
                distill = F.kl_div(
                    F.log_softmax(output["logits"].float(), dim=-1), base_probability, reduction="batchmean"
                )
                gate_penalty = (
                    torch.sigmoid(head.residual_gate).mean()
                    + torch.sigmoid(head.inspect_gate).mean()
                    + torch.sigmoid(head.lexical_gate)
                )
                loss = (
                    action_loss
                    + args.group_weight * group_loss
                    + args.inspect_weight * inspect_loss
                    + args.margin_weight * margin_loss
                    + args.distill_weight * distill
                    + args.gate_penalty * gate_penalty
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(head.parameters(), args.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            running += float(loss.detach().cpu())
        elapsed = time.monotonic() - started
        print(f"epoch={epoch}/{args.epochs} train_loss={running/len(train_loader):.6f} elapsed_min={elapsed/60:.1f}")

        if valid_loader is not None:
            head.set_calibration_bias(np.zeros(len(ACTIONS), dtype=np.float32))
            metrics, y, raw_logits, base_logits = evaluate_head(head, valid_loader, device, use_amp, amp_dtype)
            bias, calibrated = tune_class_bias(y, raw_logits)
            print(
                f"valid epoch={epoch} base_macro_f1={metrics['base_macro_f1']:.6f} "
                f"raw_macro_f1={metrics['macro_f1']:.6f} calibrated_macro_f1={calibrated:.6f}"
            )
            if calibrated > best_score:
                best_score = calibrated
                best_bias = bias
                best_epoch = epoch
                best_state = {name: value.detach().cpu().clone() for name, value in head.state_dict().items()}
                stale = 0
            else:
                stale += 1
                if stale >= args.patience:
                    print(f"early_stop epoch={epoch} best_epoch={best_epoch}")
                    break
        else:
            best_epoch = epoch

    if best_state is not None:
        head.load_state_dict(best_state, strict=True)
        head.set_calibration_bias(best_bias)
    elif args.calibration_config is not None:
        head.set_calibration_bias(final_calibration_bias)
    else:
        head.set_calibration_bias(np.zeros(len(ACTIONS), dtype=np.float32))

    # Rebuild the shared backbone only when producing the final artifact.
    integrated, tokenizer, init_config = build_model_from_model29(args.init_model29, torch.device("cpu"))
    integrated.head.load_state_dict({k: v.cpu() for k, v in head.state_dict().items()}, strict=True)
    metrics_out: dict[str, Any] = {
        "trained_on_full": args.mode == "train-full",
        "best_epoch": int(best_epoch),
        "class_bias": integrated.head.calibration_bias.cpu().float().tolist(),
    }
    if calibration_source is not None:
        source_metrics = calibration_source.get("metrics", {})
        metrics_out["validation_reference"] = {
            key: source_metrics[key]
            for key in ("base_macro_f1", "raw_macro_f1", "calibrated_macro_f1", "gain", "best_epoch")
            if key in source_metrics
        }
    if valid_loader is not None:
        integrated.head.to(device=device, dtype=torch.float16 if device.type == "cuda" else torch.float32)
        final_metrics, y, z, b = evaluate_head(integrated.head, valid_loader, device, use_amp, amp_dtype)
        metrics_out.update(
            base_macro_f1=float(final_metrics["base_macro_f1"]),
            raw_macro_f1=macro_f1(y, z - integrated.head.calibration_bias.detach().cpu().numpy()),
            calibrated_macro_f1=float(final_metrics["macro_f1"]),
            gain=float(final_metrics["macro_f1"] - final_metrics["base_macro_f1"]),
        )
        print(classification_report(y, z.argmax(1), labels=list(range(len(ACTIONS))), target_names=list(ACTIONS), digits=4, zero_division=0))
        integrated.head.to(device="cpu", dtype=torch.float32)
    training = {
        "mode": args.mode,
        "seed": args.seed,
        "train_rows": int(len(train_idx)),
        "valid_rows": int(len(valid_idx)),
        "epochs_requested": args.epochs,
        "head_lr": args.head_lr,
        "class_weight": args.class_weight,
        "loss_weights": {
            "group": args.group_weight,
            "inspect": args.inspect_weight,
            "margin": args.margin_weight,
            "distill": args.distill_weight,
            "gate_penalty": args.gate_penalty,
        },
    }
    save_model30_artifact(integrated, tokenizer, init_config, args.output_dir, int(metadata["max_length"]), metrics_out, training)


# ------------------------------ inference -----------------------------------


@torch.no_grad()
def predict_probabilities(samples: list[dict[str, Any]], model_dir: Path, batch_size: int, num_workers: int = 0) -> np.ndarray:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, config = load_model30_artifact(model_dir, device)
    dataset = FieldAwareDataset(samples, None, config["feature_config"])
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,
        pin_memory=device.type == "cuda", collate_fn=make_field_collate(tokenizer, int(config["max_length"])),
    )
    rows: list[np.ndarray] = []
    use_amp = device.type == "cuda"
    started = time.monotonic()
    for step, batch in enumerate(loader, start=1):
        batch = to_device(batch, device)
        tensor_batch = {key: value for key, value in batch.items() if torch.is_tensor(value) and key != "labels"}
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            output = model(**tensor_batch)
        rows.append(torch.softmax(output["logits"].float(), dim=-1).cpu().numpy())
        if step % 100 == 0 or step == len(loader):
            print(f"predict_step={step}/{len(loader)} elapsed_min={(time.monotonic()-started)/60:.2f}")
    return np.concatenate(rows)


def locate_data_file(data_dir: Path, name: str) -> Path:
    candidates = [data_dir / name, Path("./data") / name, Path("./open") / name]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f"Could not locate {name}; tried: {candidates}")


def write_submission(model_dir: Path, data_dir: Path, output_path: Path, batch_size: int, num_workers: int = 0) -> None:
    test_path = locate_data_file(data_dir, "test.jsonl")
    sample_path = locate_data_file(data_dir, "sample_submission.csv")
    samples = load_jsonl(test_path)
    ids = [str(x.get("id", "")) for x in samples]
    probabilities = predict_probabilities(samples, model_dir, batch_size, num_workers)
    predictions = [ACTIONS[index] for index in probabilities.argmax(axis=1)]
    prediction_map = dict(zip(ids, predictions, strict=True))
    with sample_path.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    sample_ids = [row["id"] for row in rows]
    if len(ids) != len(set(ids)) or set(ids) != set(sample_ids):
        raise ValueError("test ids and sample_submission ids do not match")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["id", "action"])
        writer.writeheader()
        for sample_id in sample_ids:
            writer.writerow({"id": sample_id, "action": prediction_map[sample_id]})
    print(f"submission_saved={output_path} rows={len(sample_ids):,}")


# -------------------------------- CLI ---------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("cache", "validate", "train-full", "predict"), required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("./data"))
    parser.add_argument("--init-model29", type=Path, default=Path("./artifacts/mdeberta_29_label_graph_smoke_limit1000"))
    parser.add_argument("--cache-path", type=Path, default=Path("./cache/model30_field_cache.safetensors"))
    parser.add_argument("--output-dir", type=Path, default=Path("./artifacts/model30_field_aware"))
    parser.add_argument("--submission-out", type=Path, default=Path("./output/submission.csv"))
    parser.add_argument("--calibration-config", type=Path, default=None)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--eval-batch-size", type=int, default=24)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--precision", choices=("fp16", "bf16", "fp32", "auto"), default="fp16")
    parser.add_argument("--head-batch-size", type=int, default=256)
    parser.add_argument("--head-eval-batch-size", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--head-lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.015)
    parser.add_argument("--warmup-ratio", type=float, default=0.06)
    parser.add_argument("--class-weight", choices=("none", "balanced", "sqrt_balanced"), default="sqrt_balanced")
    parser.add_argument("--focal-gamma", type=float, default=0.8)
    parser.add_argument("--label-smoothing", type=float, default=0.03)
    parser.add_argument("--group-weight", type=float, default=0.10)
    parser.add_argument("--inspect-weight", type=float, default=0.30)
    parser.add_argument("--margin-weight", type=float, default=0.08)
    parser.add_argument("--distill-weight", type=float, default=0.025)
    parser.add_argument("--gate-penalty", type=float, default=0.002)
    parser.add_argument("--margin", type=float, default=0.35)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--valid-size", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=20260715)
    parser.add_argument("--log-steps", type=int, default=100)
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "cache":
        extract_cache(args)
    elif args.mode in {"validate", "train-full"}:
        train_head(args)
    else:
        write_submission(args.output_dir, args.data_dir, args.submission_out, args.eval_batch_size, args.num_workers)


if __name__ == "__main__":
    main()
