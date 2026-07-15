#!/usr/bin/env bash
set -Eeuo pipefail

# Experiment 11: cache experiment-08 fusion vectors once, then train a tiny head.
# Usage: bash scripts/train_mdeberta_cached_reuse.sh {cache|validate|train-full}

PROJECT_DIR="${PROJECT_DIR:-/home/soohyun/2026 ai 경진대회}"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv_mdeberta_py311}"
RUN_MODE="${1:-train-full}"
CODE_FILE="${PROJECT_DIR}/src/mdeberta_11_cached_reuse.py"
BASE_MODEL_DIR="${BASE_MODEL_DIR_11:-${PROJECT_DIR}/artifacts/mdeberta_08_recency}"
OUTPUT_DIR="${OUTPUT_DIR_11:-${PROJECT_DIR}/artifacts/mdeberta_11_cached_reuse}"
CACHE_PATH="${CACHE_PATH_11:-${PROJECT_DIR}/artifacts/fusion_cache_08.safetensors}"
LOG_DIR="${PROJECT_DIR}/logs"

if [[ "${RUN_MODE}" != "cache" && "${RUN_MODE}" != "validate" && "${RUN_MODE}" != "train-full" ]]; then
    echo "Usage: bash scripts/train_mdeberta_cached_reuse.sh {cache|validate|train-full}" >&2
    exit 2
fi
for required in \
    "${CODE_FILE}" \
    "${DATA_DIR}/train.jsonl" \
    "${DATA_DIR}/train_labels.csv" \
    "${BASE_MODEL_DIR}/model.safetensors" \
    "${BASE_MODEL_DIR}/multimodal_config.json"; do
    if [[ ! -s "${required}" ]]; then
        echo "Required file is missing or empty: ${required}" >&2
        exit 1
    fi
done
PYTHON="${VENV_DIR}/bin/python"
if [[ ! -x "${PYTHON}" ]]; then
    echo "Missing Python environment: ${VENV_DIR}" >&2
    exit 1
fi

EXTRA_ARGS=()
if [[ -n "${LIMIT:-}" ]]; then
    EXTRA_ARGS+=(--limit "${LIMIT}")
    if [[ -z "${CACHE_PATH_11:-}" ]]; then
        CACHE_PATH="${PROJECT_DIR}/artifacts/fusion_cache_08_limit${LIMIT}.safetensors"
    fi
    if [[ -z "${OUTPUT_DIR_11:-}" ]]; then
        OUTPUT_DIR="${PROJECT_DIR}/artifacts/mdeberta_11_cached_reuse_limit${LIMIT}"
    fi
fi
if [[ "${REFRESH_CACHE_11:-0}" == "1" ]]; then
    EXTRA_ARGS+=(--refresh-cache)
fi

mkdir -p "${OUTPUT_DIR}" "${LOG_DIR}" "$(dirname -- "${CACHE_PATH}")"
LOG_FILE="${LOG_DIR}/mdeberta_11_${RUN_MODE}_$(date +%Y%m%d_%H%M%S).log"
export HF_HOME="${HF_HOME_11:-${PROJECT_DIR}/.cache/huggingface}"
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=true

echo "model=11 mode=${RUN_MODE} base=${BASE_MODEL_DIR}"
echo "cache=${CACHE_PATH} output=${OUTPUT_DIR}"
echo "encoder=frozen cache_reuse=enabled log=${LOG_FILE}"

PYTHONUNBUFFERED=1 "${PYTHON}" "${CODE_FILE}" \
    --mode "${RUN_MODE}" \
    --data-dir "${DATA_DIR}" \
    --base-model-dir "${BASE_MODEL_DIR}" \
    --cache-path "${CACHE_PATH}" \
    --output-dir "${OUTPUT_DIR}" \
    --extract-batch-size "${EXTRACT_BATCH_SIZE_11:-8}" \
    --head-batch-size "${HEAD_BATCH_SIZE_11:-1024}" \
    --eval-batch-size "${EVAL_BATCH_SIZE_11:-2048}" \
    --epochs "${EPOCHS_11:-15}" \
    --head-lr "${HEAD_LR_11:-8e-4}" \
    --weight-decay "${WEIGHT_DECAY_11:-0.01}" \
    --dropout "${DROPOUT_11:-0.2}" \
    --class-weight "${CLASS_WEIGHT_11:-sqrt_balanced}" \
    --focal-gamma "${FOCAL_GAMMA_11:-1.5}" \
    --label-smoothing "${LABEL_SMOOTHING_11:-0.03}" \
    --ovr-loss-weight "${OVR_LOSS_WEIGHT_11:-0.35}" \
    --group-loss-weight "${GROUP_LOSS_WEIGHT_11:-0.1}" \
    --distill-weight "${DISTILL_WEIGHT_11:-0.05}" \
    --residual-penalty "${RESIDUAL_PENALTY_11:-0.001}" \
    --positive-weight-cap "${POSITIVE_WEIGHT_CAP_11:-5.0}" \
    --valid-size "${VALID_SIZE_11:-0.2}" \
    --patience "${PATIENCE_11:-3}" \
    --calibration-rounds "${CALIBRATION_ROUNDS_11:-2}" \
    --calibration-max-abs "${CALIBRATION_MAX_ABS_11:-0.6}" \
    --calibration-step "${CALIBRATION_STEP_11:-0.1}" \
    --correction-grid "${CORRECTION_GRID_11:-0.0,0.25,0.5,0.75,1.0,1.25}" \
    --precision "${PRECISION_11:-fp16}" \
    --num-workers "${NUM_WORKERS_11:-0}" \
    --seed "${SEED_11:-42}" \
    "${EXTRA_ARGS[@]}" 2>&1 | tee "${LOG_FILE}"

echo "Completed: model=11, mode=${RUN_MODE}"
