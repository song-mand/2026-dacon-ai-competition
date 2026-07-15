#!/usr/bin/env bash
set -Eeuo pipefail

# Usage: bash scripts/train_qwen3_15.sh {validate|train-full|predict}

PROJECT_DIR="${PROJECT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv_mdeberta_py311}"
PYTHON="${VENV_DIR}/bin/python"
MODE="${1:-validate}"
CODE_FILE="${PROJECT_DIR}/src/qwen3_15_lora_prototype.py"
BASE_DIR="${QWEN3_BASE_DIR_15:-${PROJECT_DIR}/artifacts/pretrained/qwen3-embedding-0.6b}"
VALIDATION_DIR="${VALIDATION_DIR_15:-${PROJECT_DIR}/artifacts/qwen3_15_validation}"
FULL_DIR="${FULL_DIR_15:-${PROJECT_DIR}/artifacts/qwen3_15_full}"
SUBMISSION_OUT="${SUBMISSION_OUT_15:-${PROJECT_DIR}/output/qwen3_15.csv}"
LOG_DIR="${PROJECT_DIR}/logs"

if [[ "${MODE}" != "validate" && "${MODE}" != "train-full" && "${MODE}" != "predict" ]]; then
    echo "Usage: bash scripts/train_qwen3_15.sh {validate|train-full|predict}" >&2
    exit 2
fi
for required in "${CODE_FILE}" "${BASE_DIR}/model.safetensors" "${BASE_DIR}/config.json"; do
    if [[ ! -s "${required}" ]]; then
        echo "Required file is missing or empty: ${required}" >&2
        exit 1
    fi
done
if [[ ! -x "${PYTHON}" ]]; then
    echo "Missing environment: ${VENV_DIR}" >&2
    exit 1
fi

OUTPUT_DIR="${VALIDATION_DIR}"
if [[ "${MODE}" == "train-full" || "${MODE}" == "predict" ]]; then
    OUTPUT_DIR="${FULL_DIR}"
fi
EXTRA_ARGS=()
if [[ -n "${LIMIT:-}" ]]; then
    EXTRA_ARGS+=(--limit "${LIMIT}")
    if [[ "${MODE}" == "validate" && -z "${VALIDATION_DIR_15:-}" ]]; then
        OUTPUT_DIR="${PROJECT_DIR}/artifacts/qwen3_15_validation_limit${LIMIT}"
    fi
fi
if [[ "${GRADIENT_CHECKPOINTING_15:-1}" == "0" ]]; then
    EXTRA_ARGS+=(--no-gradient-checkpointing)
else
    EXTRA_ARGS+=(--gradient-checkpointing)
fi

mkdir -p "${OUTPUT_DIR}" "${LOG_DIR}" "$(dirname -- "${SUBMISSION_OUT}")"
LOG_FILE="${LOG_DIR}/qwen3_15_${MODE}_$(date +%Y%m%d_%H%M%S).log"

export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=true
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "model=15 mode=${MODE} base=${BASE_DIR} output=${OUTPUT_DIR}"
echo "epochs=${EPOCHS_15:-2} batch=${BATCH_SIZE_15:-4} grad_accum=${GRAD_ACCUMULATION_15:-8} max_length=${MAX_LENGTH_15:-384}"
echo "lora_last_layers=${LORA_LAST_LAYERS_15:-8} rank=${LORA_RANK_15:-16} precision=${PRECISION_15:-fp16}"
echo "log=${LOG_FILE}"

PYTHONHASHSEED="${SEED_15:-42}" PYTHONUNBUFFERED=1 "${PYTHON}" "${CODE_FILE}" \
    --mode "${MODE}" \
    --data-dir "${DATA_DIR}" \
    --base-dir "${BASE_DIR}" \
    --output-dir "${OUTPUT_DIR}" \
    --validation-dir "${VALIDATION_DIR}" \
    --submission-out "${SUBMISSION_OUT}" \
    --epochs "${EPOCHS_15:-2}" \
    --batch-size "${BATCH_SIZE_15:-4}" \
    --eval-batch-size "${EVAL_BATCH_SIZE_15:-8}" \
    --grad-accumulation "${GRAD_ACCUMULATION_15:-8}" \
    --max-length "${MAX_LENGTH_15:-384}" \
    --recent-events "${RECENT_EVENTS_15:-8}" \
    --encoder-lr "${ENCODER_LR_15:-1e-4}" \
    --head-lr "${HEAD_LR_15:-5e-4}" \
    --weight-decay "${WEIGHT_DECAY_15:-0.01}" \
    --warmup-ratio "${WARMUP_RATIO_15:-0.05}" \
    --lora-last-layers "${LORA_LAST_LAYERS_15:-8}" \
    --lora-rank "${LORA_RANK_15:-16}" \
    --lora-alpha "${LORA_ALPHA_15:-32}" \
    --lora-dropout "${LORA_DROPOUT_15:-0.05}" \
    --structured-hidden "${STRUCTURED_HIDDEN_15:-128}" \
    --dropout "${DROPOUT_15:-0.15}" \
    --class-weight "${CLASS_WEIGHT_15:-sqrt_balanced}" \
    --focal-gamma "${FOCAL_GAMMA_15:-1.0}" \
    --label-smoothing "${LABEL_SMOOTHING_15:-0.02}" \
    --prototype-loss-weight "${PROTOTYPE_LOSS_WEIGHT_15:-0.25}" \
    --group-loss-weight "${GROUP_LOSS_WEIGHT_15:-0.10}" \
    --valid-size "${VALID_SIZE_15:-0.20}" \
    --patience "${PATIENCE_15:-1}" \
    --calibration-rounds "${CALIBRATION_ROUNDS_15:-2}" \
    --calibration-max-abs "${CALIBRATION_MAX_ABS_15:-0.6}" \
    --calibration-step "${CALIBRATION_STEP_15:-0.1}" \
    --max-grad-norm "${MAX_GRAD_NORM_15:-1.0}" \
    --precision "${PRECISION_15:-fp16}" \
    --num-workers "${NUM_WORKERS_15:-0}" \
    --log-steps "${LOG_STEPS_15:-100}" \
    --seed "${SEED_15:-42}" \
    "${EXTRA_ARGS[@]}" 2>&1 | tee "${LOG_FILE}"

echo "Completed: model=15, mode=${MODE}"
