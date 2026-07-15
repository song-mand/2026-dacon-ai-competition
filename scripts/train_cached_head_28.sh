#!/usr/bin/env bash
set -Eeuo pipefail

# Frozen honest encoder + cached macro residual head.
# Usage: bash scripts/train_cached_head_28.sh {cache|validate|evaluate}

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd -- "${SCRIPT_DIR}/.." && pwd)}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv_mdeberta_py311}"
PYTHON="${VENV_DIR}/bin/python"
MODE="${1:-validate}"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data}"
BASE_MODEL_DIR="${BASE_MODEL_DIR_28:-${PROJECT_DIR}/artifacts/mdeberta_28_honest_sim_e2}"
CACHE_PATH="${CACHE_PATH_28:-${PROJECT_DIR}/artifacts/cache/fusion_28_honest_e2.safetensors}"
HEAD_DIR="${HEAD_DIR_28:-${PROJECT_DIR}/artifacts/cached_head_28_honest}"
DEV_IDS="${HEAD_DEV_IDS_28:-${PROJECT_DIR}/artifacts/splits/holdout_28_head_dev_ids.txt}"
EVAL_IDS="${FINAL_EVAL_IDS_28:-${PROJECT_DIR}/artifacts/splits/holdout_28_final_eval_ids.txt}"
CODE_FILE="${PROJECT_DIR}/src/mdeberta_11_cached_reuse.py"
EVAL_FILE="${PROJECT_DIR}/analysis/evaluate_cached_head_28.py"

case "${MODE}" in cache|validate|evaluate) ;; *) echo "Usage: $0 {cache|validate|evaluate}" >&2; exit 2;; esac
for required in "${PYTHON}" "${CODE_FILE}" "${DATA_DIR}/train.jsonl" "${DATA_DIR}/train_labels.csv" "${BASE_MODEL_DIR}/model.safetensors"; do
    if [[ ! -s "${required}" ]]; then echo "Missing: ${required}" >&2; exit 1; fi
done
if [[ "${MODE}" == "evaluate" ]]; then
    for required in "${CACHE_PATH}" "${HEAD_DIR}/head.safetensors" "${EVAL_IDS}" "${EVAL_FILE}"; do
        if [[ ! -s "${required}" ]]; then echo "Missing: ${required}" >&2; exit 1; fi
    done
    PYTHONPATH="${PROJECT_DIR}/src" "${PYTHON}" "${EVAL_FILE}" \
        --data-dir "${DATA_DIR}" --cache "${CACHE_PATH}" \
        --head-dir "${HEAD_DIR}" --eval-ids "${EVAL_IDS}" \
        --batch-size "${EVAL_BATCH_SIZE_28:-2048}"
    exit 0
fi
if [[ "${MODE}" == "validate" ]]; then
    for required in "${CACHE_PATH}" "${DEV_IDS}" "${EVAL_IDS}"; do
        if [[ ! -s "${required}" ]]; then echo "Missing: ${required}" >&2; exit 1; fi
    done
fi

export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=true
ARGS=(
    --mode "${MODE}" --data-dir "${DATA_DIR}" --base-model-dir "${BASE_MODEL_DIR}"
    --cache-path "${CACHE_PATH}" --output-dir "${HEAD_DIR}"
    --extract-batch-size "${EXTRACT_BATCH_SIZE_28:-8}"
    --head-batch-size "${HEAD_BATCH_SIZE_28:-1024}" --eval-batch-size "${EVAL_BATCH_SIZE_28:-2048}"
    --epochs "${HEAD_EPOCHS_28:-20}" --head-lr "${HEAD_LR_CACHED_28:-8e-4}"
    --class-weight "${HEAD_CLASS_WEIGHT_28:-sqrt_balanced}" --focal-gamma "${HEAD_FOCAL_GAMMA_28:-1.5}"
    --ovr-loss-weight "${HEAD_OVR_WEIGHT_28:-0.35}" --group-loss-weight "${HEAD_GROUP_WEIGHT_28:-0.1}"
    --distill-weight "${HEAD_DISTILL_WEIGHT_28:-0.05}" --patience "${HEAD_PATIENCE_28:-4}"
    --seed "${HEAD_SEED_28:-42}"
)
if [[ "${MODE}" == "validate" ]]; then
    ARGS+=(--validation-ids "${DEV_IDS}" --exclude-ids "${EVAL_IDS}")
fi
PYTHONUNBUFFERED=1 "${PYTHON}" "${CODE_FILE}" "${ARGS[@]}"
