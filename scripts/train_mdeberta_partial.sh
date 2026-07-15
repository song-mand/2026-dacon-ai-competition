#!/usr/bin/env bash
set -Eeuo pipefail

# Experiment 13: warm-start experiment 08 and train only the last encoder blocks.
# Usage: bash scripts/train_mdeberta_partial.sh {train-full|validate}

PROJECT_DIR="${PROJECT_DIR:-/home/soohyun/2026 ai 경진대회}"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv_mdeberta_py311}"
RUN_MODE="${1:-train-full}"
CODE_FILE="${PROJECT_DIR}/src/mdeberta_06_multimodal.py"
INIT_ARTIFACT="${INIT_ARTIFACT_13:-${PROJECT_DIR}/artifacts/mdeberta_08_recency}"
OUTPUT_DIR="${OUTPUT_DIR_13:-${PROJECT_DIR}/artifacts/mdeberta_13_partial_top2}"
LOG_DIR="${PROJECT_DIR}/logs"
PYTHON="${VENV_DIR}/bin/python"

if [[ "${RUN_MODE}" != "train-full" && "${RUN_MODE}" != "validate" ]]; then
    echo "Usage: bash scripts/train_mdeberta_partial.sh {train-full|validate}" >&2
    exit 2
fi
for required in \
    "${CODE_FILE}" \
    "${DATA_DIR}/train.jsonl" \
    "${DATA_DIR}/train_labels.csv" \
    "${INIT_ARTIFACT}/model.safetensors" \
    "${INIT_ARTIFACT}/multimodal_config.json"; do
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
    if [[ -z "${OUTPUT_DIR_13:-}" ]]; then
        OUTPUT_DIR="${PROJECT_DIR}/artifacts/mdeberta_13_partial_limit${LIMIT}"
    fi
fi
mkdir -p "${OUTPUT_DIR}" "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/mdeberta_13_${RUN_MODE}_$(date +%Y%m%d_%H%M%S).log"

export HF_HOME="${HF_HOME_13:-${PROJECT_DIR}/.cache/huggingface}"
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=true
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "model=13 mode=${RUN_MODE} init=${INIT_ARTIFACT} output=${OUTPUT_DIR}"
echo "train_last_encoder_layers=${TRAIN_LAST_ENCODER_LAYERS_13:-2}"
echo "encoder_lr=${ENCODER_LR_13:-5e-6} head_lr=${HEAD_LR_13:-1e-4}"
echo "log=${LOG_FILE}"

PYTHONHASHSEED="${SEED_13:-42}" PYTHONUNBUFFERED=1 "${PYTHON}" "${CODE_FILE}" \
    --data-dir "${DATA_DIR}" \
    --mode "${RUN_MODE}" \
    --output-dir "${OUTPUT_DIR}" \
    --experiment-name 13_mdeberta08_partial_top_layers \
    --init-artifact "${INIT_ARTIFACT}" \
    --history-recency-markers \
    --train-last-encoder-layers "${TRAIN_LAST_ENCODER_LAYERS_13:-2}" \
    --epochs "${EPOCHS_13:-1}" \
    --batch-size "${BATCH_SIZE_13:-4}" \
    --eval-batch-size "${EVAL_BATCH_SIZE_13:-8}" \
    --grad-accumulation "${GRAD_ACCUMULATION_13:-8}" \
    --max-length "${MAX_LENGTH_13:-512}" \
    --recent-events "${RECENT_EVENTS_13:-6}" \
    --max-actions "${MAX_ACTIONS_13:-6}" \
    --encoder-lr "${ENCODER_LR_13:-5e-6}" \
    --head-lr "${HEAD_LR_13:-1e-4}" \
    --weight-decay "${WEIGHT_DECAY_13:-0.01}" \
    --warmup-ratio "${WARMUP_RATIO_13:-0.03}" \
    --label-smoothing "${LABEL_SMOOTHING_13:-0.03}" \
    --class-weight "${CLASS_WEIGHT_13:-sqrt_balanced}" \
    --focal-gamma "${FOCAL_GAMMA_13:-1.0}" \
    --dropout "${DROPOUT_13:-0.2}" \
    --aux-group-weight "${AUX_GROUP_WEIGHT_13:-0.15}" \
    --max-grad-norm "${MAX_GRAD_NORM_13:-1.0}" \
    --precision "${PRECISION_13:-fp16}" \
    --valid-size "${VALID_SIZE_13:-0.2}" \
    --seed "${SEED_13:-42}" \
    --log-steps "${LOG_STEPS_13:-100}" \
    --num-workers "${NUM_WORKERS_13:-0}" \
    "${EXTRA_ARGS[@]}" 2>&1 | tee "${LOG_FILE}"

echo "Completed: model=13, mode=${RUN_MODE}"
