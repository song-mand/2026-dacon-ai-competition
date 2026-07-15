#!/usr/bin/env bash
set -Eeuo pipefail

# Package experiment 13 through the proven experiment-08 offline runner.

PROJECT_DIR="${PROJECT_DIR:-/home/soohyun/2026 ai 경진대회}"
MODEL_DIR="${TRANSFORMER_MODEL_DIR_13:-${PROJECT_DIR}/artifacts/mdeberta_13_partial_top2}"
LR_MODEL="${LR_MODEL_PATH_13:-${PROJECT_DIR}/artifacts/lr_05_context_tfidf.joblib}"
WEIGHT="${TRANSFORMER_WEIGHT_13:-0.9}"
BATCH_SIZE="${TRANSFORMER_BATCH_SIZE_13:-8}"
ZIP_PATH="${ZIP_PATH:-${PROJECT_DIR}/mdeberta_13_partial_lr10_$(date +%Y%m%d_%H%M%S).zip}"

TRANSFORMER_MODEL_DIR_08="${MODEL_DIR}" \
LR_MODEL_PATH_08="${LR_MODEL}" \
TRANSFORMER_WEIGHT_08="${WEIGHT}" \
TRANSFORMER_BATCH_SIZE_08="${BATCH_SIZE}" \
ZIP_PATH="${ZIP_PATH}" \
SMOKE_TEST="${SMOKE_TEST:-1}" \
bash "${PROJECT_DIR}/scripts/package_mdeberta_recency.sh"
