#!/usr/bin/env bash
set -Eeuo pipefail

# Train experiment 07: 14-class head + 4-group auxiliary head.
#
# Usage:
#   bash scripts/train_mdeberta_aux.sh train-full
#   bash scripts/train_mdeberta_aux.sh validate
#
# Every important hyperparameter can be overridden with *_07 environment vars.

PROJECT_DIR="${PROJECT_DIR:-/home/soohyun/2026 ai 경진대회}"
CODE_DIR="${CODE_DIR:-${PROJECT_DIR}/src}"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv_mdeberta_py311}"
RUN_MODE="${1:-train-full}"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

CODE_FILE="${CODE_DIR}/mdeberta_06_multimodal.py"
OUTPUT_DIR="${OUTPUT_DIR_07:-${PROJECT_DIR}/artifacts/mdeberta_07_aux}"
INIT_ARTIFACT="${INIT_ARTIFACT_07:-${PROJECT_DIR}/artifacts/mdeberta_06}"
LOG_DIR="${PROJECT_DIR}/logs"

if [[ "${RUN_MODE}" != "validate" && "${RUN_MODE}" != "train-full" ]]; then
    echo "Usage: bash scripts/train_mdeberta_aux.sh {validate|train-full}" >&2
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
    echo "Run scripts/train_mdeberta.sh once to install it." >&2
    exit 1
fi
for required_file in train.jsonl train_labels.csv; do
    if [[ ! -s "${DATA_DIR}/${required_file}" ]]; then
        echo "Missing or empty data file: ${DATA_DIR}/${required_file}" >&2
        exit 1
    fi
done

INIT_ARGS=()
if [[ "${INIT_ARTIFACT}" != "none" ]]; then
    if [[ ! -s "${INIT_ARTIFACT}/model.safetensors" ]]; then
        echo "Warm-start artifact is missing: ${INIT_ARTIFACT}" >&2
        exit 1
    fi
    INIT_ARGS+=(--init-artifact "${INIT_ARTIFACT}")
    if [[ "${RUN_MODE}" == "validate" ]]; then
        echo "WARNING: warm-start artifact may already contain validation rows." >&2
        echo "Use INIT_ARTIFACT_07=none for an unbiased validation run." >&2
    fi
fi

EXTRA_ARGS=()
if [[ -n "${LIMIT:-}" ]]; then
    EXTRA_ARGS+=(--limit "${LIMIT}")
fi

mkdir -p "${OUTPUT_DIR}" "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/mdeberta_07_aux_${RUN_MODE}_$(date +%Y%m%d_%H%M%S).log"
PYTHON="${VENV_DIR}/bin/python"

export HF_HOME="${HF_HOME_07:-${PROJECT_DIR}/.cache/huggingface}"
export TOKENIZERS_PARALLELISM=true
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "model=07 mode=${RUN_MODE} output=${OUTPUT_DIR}"
echo "init_artifact=${INIT_ARTIFACT}"
echo "aux_group_weight=${AUX_GROUP_WEIGHT_07:-0.2}"
echo "log=${LOG_FILE}"

PYTHONHASHSEED="${SEED_07:-42}" PYTHONUNBUFFERED=1 "${PYTHON}" "${CODE_FILE}" \
    --data-dir "${DATA_DIR}" \
    --mode "${RUN_MODE}" \
    --output-dir "${OUTPUT_DIR}" \
    --experiment-name 07_mdeberta_aux_ensemble \
    --epochs "${EPOCHS_07:-1}" \
    --batch-size "${BATCH_SIZE_07:-4}" \
    --eval-batch-size "${EVAL_BATCH_SIZE_07:-8}" \
    --grad-accumulation "${GRAD_ACCUMULATION_07:-8}" \
    --max-length "${MAX_LENGTH_07:-512}" \
    --recent-events "${RECENT_EVENTS_07:-6}" \
    --max-actions "${MAX_ACTIONS_07:-6}" \
    --encoder-lr "${ENCODER_LR_07:-1e-5}" \
    --head-lr "${HEAD_LR_07:-3e-4}" \
    --weight-decay "${WEIGHT_DECAY_07:-0.01}" \
    --warmup-ratio "${WARMUP_RATIO_07:-0.03}" \
    --label-smoothing "${LABEL_SMOOTHING_07:-0.05}" \
    --class-weight "${CLASS_WEIGHT_07:-balanced}" \
    --dropout "${DROPOUT_07:-0.2}" \
    --aux-group-weight "${AUX_GROUP_WEIGHT_07:-0.2}" \
    --max-grad-norm "${MAX_GRAD_NORM_07:-1.0}" \
    --precision "${PRECISION_07:-fp16}" \
    --valid-size "${VALID_SIZE_07:-0.2}" \
    --seed "${SEED_07:-42}" \
    --log-steps "${LOG_STEPS_07:-100}" \
    --num-workers "${NUM_WORKERS_07:-0}" \
    "${INIT_ARGS[@]}" \
    "${EXTRA_ARGS[@]}" 2>&1 | tee "${LOG_FILE}"

echo "Completed: model=07, mode=${RUN_MODE}"
