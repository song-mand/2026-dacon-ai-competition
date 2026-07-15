#!/usr/bin/env bash
set -Eeuo pipefail

# Train experiment 08: history recency markers + 4-group auxiliary loss.
# The default warm start is the full experiment-07 artifact.
#
# Usage:
#   bash scripts/train_mdeberta_recency.sh train-full
#   bash scripts/train_mdeberta_recency.sh validate
#
# Hyperparameters can be overridden with *_08 environment variables.

PROJECT_DIR="${PROJECT_DIR:-/home/soohyun/2026 ai 경진대회}"
CODE_DIR="${CODE_DIR:-${PROJECT_DIR}/src}"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv_mdeberta_py311}"
RUN_MODE="${1:-train-full}"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

CODE_FILE="${CODE_DIR}/mdeberta_06_multimodal.py"
OUTPUT_DIR="${OUTPUT_DIR_08:-${PROJECT_DIR}/artifacts/mdeberta_08_recency}"
INIT_ARTIFACT="${INIT_ARTIFACT_08:-${PROJECT_DIR}/artifacts/mdeberta_07_aux}"
LOG_DIR="${PROJECT_DIR}/logs"

if [[ "${RUN_MODE}" != "validate" && "${RUN_MODE}" != "train-full" ]]; then
    echo "Usage: bash scripts/train_mdeberta_recency.sh {validate|train-full}" >&2
    exit 2
fi
if [[ ! -s "${CODE_FILE}" ]]; then
    CODE_FILE="${SCRIPT_DIR}/../src/mdeberta_06_multimodal.py"
fi
if [[ ! -s "${CODE_FILE}" ]]; then
    echo "Missing or empty mDeBERTa model code" >&2
    exit 1
fi
if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
    echo "Missing Python 3.11 Transformer environment: ${VENV_DIR}" >&2
    exit 1
fi
for required_file in train.jsonl train_labels.csv; do
    if [[ ! -s "${DATA_DIR}/${required_file}" ]]; then
        echo "Missing or empty data file: ${DATA_DIR}/${required_file}" >&2
        exit 1
    fi
done
if [[ ! -s "${INIT_ARTIFACT}/model.safetensors" ]]; then
    echo "Warm-start artifact is missing: ${INIT_ARTIFACT}" >&2
    exit 1
fi

EXTRA_ARGS=()
if [[ -n "${LIMIT:-}" ]]; then
    EXTRA_ARGS+=(--limit "${LIMIT}")
fi

mkdir -p "${OUTPUT_DIR}" "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/mdeberta_08_recency_${RUN_MODE}_$(date +%Y%m%d_%H%M%S).log"
PYTHON="${VENV_DIR}/bin/python"

export HF_HOME="${HF_HOME_08:-${PROJECT_DIR}/.cache/huggingface}"
export TOKENIZERS_PARALLELISM=true
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "model=08 mode=${RUN_MODE} output=${OUTPUT_DIR}"
echo "init_artifact=${INIT_ARTIFACT}"
echo "history_recency_markers=enabled"
echo "aux_group_weight=${AUX_GROUP_WEIGHT_08:-0.2}"
echo "log=${LOG_FILE}"

PYTHONHASHSEED="${SEED_08:-42}" PYTHONUNBUFFERED=1 "${PYTHON}" "${CODE_FILE}" \
    --data-dir "${DATA_DIR}" \
    --mode "${RUN_MODE}" \
    --output-dir "${OUTPUT_DIR}" \
    --experiment-name 08_mdeberta_history_recency \
    --init-artifact "${INIT_ARTIFACT}" \
    --history-recency-markers \
    --epochs "${EPOCHS_08:-1}" \
    --batch-size "${BATCH_SIZE_08:-4}" \
    --eval-batch-size "${EVAL_BATCH_SIZE_08:-8}" \
    --grad-accumulation "${GRAD_ACCUMULATION_08:-8}" \
    --max-length "${MAX_LENGTH_08:-512}" \
    --recent-events "${RECENT_EVENTS_08:-6}" \
    --max-actions "${MAX_ACTIONS_08:-6}" \
    --encoder-lr "${ENCODER_LR_08:-1e-5}" \
    --head-lr "${HEAD_LR_08:-3e-4}" \
    --weight-decay "${WEIGHT_DECAY_08:-0.01}" \
    --warmup-ratio "${WARMUP_RATIO_08:-0.03}" \
    --label-smoothing "${LABEL_SMOOTHING_08:-0.05}" \
    --class-weight "${CLASS_WEIGHT_08:-balanced}" \
    --dropout "${DROPOUT_08:-0.2}" \
    --aux-group-weight "${AUX_GROUP_WEIGHT_08:-0.2}" \
    --max-grad-norm "${MAX_GRAD_NORM_08:-1.0}" \
    --precision "${PRECISION_08:-fp16}" \
    --valid-size "${VALID_SIZE_08:-0.2}" \
    --seed "${SEED_08:-42}" \
    --log-steps "${LOG_STEPS_08:-100}" \
    --num-workers "${NUM_WORKERS_08:-0}" \
    "${EXTRA_ARGS[@]}" 2>&1 | tee "${LOG_FILE}"

echo "Completed: model=08, mode=${RUN_MODE}"
