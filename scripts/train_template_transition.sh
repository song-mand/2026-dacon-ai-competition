#!/usr/bin/env bash
set -Eeuo pipefail

# Experiment 12: train a normalized template/action-transition expert.

PROJECT_DIR="${PROJECT_DIR:-/home/soohyun/2026 ai 경진대회}"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv_mdeberta_py311}"
CODE_FILE="${PROJECT_DIR}/src/template_12_transition_expert.py"
CACHE_PATH="${CACHE_PATH_12:-${PROJECT_DIR}/artifacts/fusion_cache_08.safetensors}"
HEAD_DIR="${HEAD_DIR_12:-${PROJECT_DIR}/artifacts/mdeberta_11_cached_reuse}"
LR_MODEL_PATH="${LR_MODEL_PATH_12:-${PROJECT_DIR}/artifacts/lr_05_context_tfidf.joblib}"
MODEL_OUT="${MODEL_OUT_12:-${PROJECT_DIR}/artifacts/template_12_transition_expert.joblib}"
LOG_DIR="${PROJECT_DIR}/logs"
PYTHON="${VENV_DIR}/bin/python"

for required in \
    "${CODE_FILE}" \
    "${DATA_DIR}/train.jsonl" \
    "${DATA_DIR}/train_labels.csv" \
    "${CACHE_PATH}" \
    "${HEAD_DIR}/head.safetensors" \
    "${HEAD_DIR}/cached_head_config.json" \
    "${LR_MODEL_PATH}"; do
    if [[ ! -s "${required}" ]]; then
        echo "Required file is missing or empty: ${required}" >&2
        exit 1
    fi
done
if [[ ! -x "${PYTHON}" ]]; then
    echo "Missing Python environment: ${VENV_DIR}" >&2
    exit 1
fi

EXTRA_ARGS=()
if [[ -n "${LIMIT:-}" ]]; then
    EXTRA_ARGS+=(--limit "${LIMIT}")
    if [[ -z "${MODEL_OUT_12:-}" ]]; then
        MODEL_OUT="${PROJECT_DIR}/artifacts/template_12_limit${LIMIT}.joblib"
    fi
fi
mkdir -p "$(dirname -- "${MODEL_OUT}")" "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/template_12_$(date +%Y%m%d_%H%M%S).log"
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1

CORRECTION_ARGS=()
if [[ "${CORRECTION_WEIGHT_12:-auto}" != "auto" ]]; then
    CORRECTION_ARGS+=(--correction-weight "${CORRECTION_WEIGHT_12}")
fi

echo "model=12 transformer_training=none"
echo "cache=${CACHE_PATH} head=${HEAD_DIR} output=${MODEL_OUT}"
echo "log=${LOG_FILE}"

PYTHONUNBUFFERED=1 "${PYTHON}" "${CODE_FILE}" \
    --data-dir "${DATA_DIR}" \
    --cache-path "${CACHE_PATH}" \
    --head-dir "${HEAD_DIR}" \
    --lr-model-path "${LR_MODEL_PATH}" \
    --model-out "${MODEL_OUT}" \
    --transformer-weight "${TRANSFORMER_WEIGHT_12:-0.9}" \
    --head-batch-size "${HEAD_BATCH_SIZE_12:-4096}" \
    --lr-batch-size "${LR_BATCH_SIZE_12:-5000}" \
    --prefix-tokens "${PREFIX_TOKENS_12:-14}" \
    --valid-size "${VALID_SIZE_12:-0.2}" \
    --random-state "${SEED_12:-42}" \
    --support-grid "${SUPPORT_GRID_12:-2,3,4,5,8,12,20}" \
    --purity-grid "${PURITY_GRID_12:-0.60,0.70,0.80,0.85,0.90,0.95,1.0}" \
    --base-confidence-grid "${BASE_CONFIDENCE_GRID_12:-0.45,0.55,0.65,0.75,0.85,0.95}" \
    --advantage-grid="${ADVANTAGE_GRID_12:--0.05,0.0,0.05,0.10,0.15}" \
    --conservative-support "${CONSERVATIVE_SUPPORT_12:-5}" \
    --conservative-purity "${CONSERVATIVE_PURITY_12:-0.90}" \
    --conservative-base-confidence "${CONSERVATIVE_BASE_CONFIDENCE_12:-0.85}" \
    --conservative-advantage "${CONSERVATIVE_ADVANTAGE_12:-0.05}" \
    --conservative-min-class-cases "${CONSERVATIVE_MIN_CLASS_CASES_12:-5}" \
    --conservative-min-class-precision "${CONSERVATIVE_MIN_CLASS_PRECISION_12:-0.85}" \
    "${CORRECTION_ARGS[@]}" \
    "${EXTRA_ARGS[@]}" 2>&1 | tee "${LOG_FILE}"

echo "Completed: model=12"
