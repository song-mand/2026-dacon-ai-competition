#!/usr/bin/env bash
set -Eeuo pipefail

# Experiment 14: cache EmbeddingGemma prompt vectors and train a small head.
# Usage: bash scripts/train_embeddinggemma_14.sh {cache|validate|train-full|predict}

PROJECT_DIR="${PROJECT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv_mdeberta_py311}"
PYTHON="${VENV_DIR}/bin/python"
MODE="${1:-validate}"
CODE_FILE="${PROJECT_DIR}/src/embeddinggemma_14_semantic.py"
ENCODER_DIR="${EMBEDDINGGEMMA_DIR_14:-${PROJECT_DIR}/artifacts/pretrained/embeddinggemma-300m-bf16}"
CACHE_PATH="${CACHE_PATH_14:-${PROJECT_DIR}/artifacts/cache/embeddinggemma_14_train.safetensors}"
OUTPUT_DIR="${OUTPUT_DIR_14:-${PROJECT_DIR}/artifacts/embeddinggemma_14_semantic}"
SUBMISSION_OUT="${SUBMISSION_OUT_14:-${PROJECT_DIR}/output/embeddinggemma_14.csv}"
LOG_DIR="${PROJECT_DIR}/logs"

if [[ "${MODE}" != "cache" && "${MODE}" != "validate" && "${MODE}" != "train-full" && "${MODE}" != "predict" ]]; then
    echo "Usage: bash scripts/train_embeddinggemma_14.sh {cache|validate|train-full|predict}" >&2
    exit 2
fi
for required in "${CODE_FILE}" "${DATA_DIR}/train.jsonl" "${DATA_DIR}/train_labels.csv" "${ENCODER_DIR}/modules.json"; do
    if [[ ! -s "${required}" ]]; then
        echo "Required file is missing or empty: ${required}" >&2
        exit 1
    fi
done
if [[ ! -x "${PYTHON}" ]]; then
    echo "Missing environment: ${VENV_DIR}" >&2
    exit 1
fi

EXTRA_ARGS=()
if [[ -n "${LIMIT:-}" ]]; then
    EXTRA_ARGS+=(--limit "${LIMIT}")
    if [[ -z "${CACHE_PATH_14:-}" ]]; then
        CACHE_PATH="${PROJECT_DIR}/artifacts/cache/embeddinggemma_14_limit${LIMIT}.safetensors"
    fi
    if [[ -z "${OUTPUT_DIR_14:-}" ]]; then
        OUTPUT_DIR="${PROJECT_DIR}/artifacts/embeddinggemma_14_limit${LIMIT}"
    fi
fi
if [[ "${REFRESH_CACHE_14:-0}" == "1" ]]; then
    EXTRA_ARGS+=(--refresh-cache)
fi

mkdir -p "$(dirname -- "${CACHE_PATH}")" "${OUTPUT_DIR}" "${LOG_DIR}" "$(dirname -- "${SUBMISSION_OUT}")"
LOG_FILE="${LOG_DIR}/embeddinggemma_14_${MODE}_$(date +%Y%m%d_%H%M%S).log"

export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=true
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "model=14 mode=${MODE} encoder=${ENCODER_DIR}"
echo "cache=${CACHE_PATH} output=${OUTPUT_DIR}"
echo "precision=${PRECISION_14:-auto} extract_batch=${EXTRACT_BATCH_SIZE_14:-32} max_length=${MAX_LENGTH_14:-256}"
echo "log=${LOG_FILE}"

PYTHONHASHSEED="${SEED_14:-42}" PYTHONUNBUFFERED=1 "${PYTHON}" "${CODE_FILE}" \
    --mode "${MODE}" \
    --data-dir "${DATA_DIR}" \
    --encoder-dir "${ENCODER_DIR}" \
    --cache-path "${CACHE_PATH}" \
    --output-dir "${OUTPUT_DIR}" \
    --submission-out "${SUBMISSION_OUT}" \
    --extract-batch-size "${EXTRACT_BATCH_SIZE_14:-32}" \
    --encode-chunk-size "${ENCODE_CHUNK_SIZE_14:-8192}" \
    --head-batch-size "${HEAD_BATCH_SIZE_14:-1024}" \
    --eval-batch-size "${EVAL_BATCH_SIZE_14:-2048}" \
    --max-length "${MAX_LENGTH_14:-256}" \
    --precision "${PRECISION_14:-auto}" \
    --epochs "${EPOCHS_14:-20}" \
    --head-lr "${HEAD_LR_14:-8e-4}" \
    --weight-decay "${WEIGHT_DECAY_14:-0.01}" \
    --hidden-dim "${HIDDEN_DIM_14:-384}" \
    --structured-hidden-dim "${STRUCTURED_HIDDEN_DIM_14:-96}" \
    --dropout "${DROPOUT_14:-0.15}" \
    --class-weight "${CLASS_WEIGHT_14:-sqrt_balanced}" \
    --focal-gamma "${FOCAL_GAMMA_14:-1.0}" \
    --label-smoothing "${LABEL_SMOOTHING_14:-0.02}" \
    --group-loss-weight "${GROUP_LOSS_WEIGHT_14:-0.10}" \
    --valid-size "${VALID_SIZE_14:-0.20}" \
    --patience "${PATIENCE_14:-4}" \
    --min-delta "${MIN_DELTA_14:-1e-4}" \
    --calibration-rounds "${CALIBRATION_ROUNDS_14:-2}" \
    --calibration-max-abs "${CALIBRATION_MAX_ABS_14:-0.6}" \
    --calibration-step "${CALIBRATION_STEP_14:-0.1}" \
    --max-grad-norm "${MAX_GRAD_NORM_14:-1.0}" \
    --max-code-languages "${MAX_CODE_LANGUAGES_14:-24}" \
    --seed "${SEED_14:-42}" \
    "${EXTRA_ARGS[@]}" 2>&1 | tee "${LOG_FILE}"

echo "Completed: model=14, mode=${MODE}"
