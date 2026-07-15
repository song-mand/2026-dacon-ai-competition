#!/usr/bin/env bash
set -Eeuo pipefail

# Experiment 09: dual-stream prompt/history + hierarchical transition experts.
#
# Unbiased validation starts from the public pretrained encoder:
#   bash scripts/train_mdeberta_hierarchical.sh validate
#
# Full training warm-starts from experiment 08 by default:
#   bash scripts/train_mdeberta_hierarchical.sh train-full

PROJECT_DIR="${PROJECT_DIR:-/home/soohyun/2026 ai 경진대회}"
CODE_DIR="${CODE_DIR:-${PROJECT_DIR}/src}"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv_mdeberta_py311}"
RUN_MODE="${1:-validate}"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CODE_FILE="${CODE_DIR}/mdeberta_09_hierarchical_transition.py"
LOG_DIR="${PROJECT_DIR}/logs"

if [[ "${RUN_MODE}" != "validate" && "${RUN_MODE}" != "train-full" ]]; then
    echo "Usage: bash scripts/train_mdeberta_hierarchical.sh {validate|train-full}" >&2
    exit 2
fi
if [[ "${RUN_MODE}" == "validate" ]]; then
    DEFAULT_INIT="none"
    DEFAULT_CALIBRATION="none"
    DEFAULT_OUTPUT="${PROJECT_DIR}/artifacts/mdeberta_09_validate"
    DEFAULT_EPOCHS=3
    DEFAULT_ENCODER_LR=2e-5
    DEFAULT_HEAD_LR=3e-4
else
    VALIDATED_09="${PROJECT_DIR}/artifacts/mdeberta_09_validate"
    if [[ -s "${VALIDATED_09}/model.safetensors" && -s "${VALIDATED_09}/hierarchical_config.json" ]]; then
        DEFAULT_INIT="${VALIDATED_09}"
        DEFAULT_CALIBRATION="${VALIDATED_09}"
        DEFAULT_HEAD_LR=1e-4
    else
        DEFAULT_INIT="${PROJECT_DIR}/artifacts/mdeberta_08_recency"
        DEFAULT_CALIBRATION="none"
        DEFAULT_HEAD_LR=3e-4
    fi
    DEFAULT_OUTPUT="${PROJECT_DIR}/artifacts/mdeberta_09_hierarchical"
    DEFAULT_EPOCHS=1
    DEFAULT_ENCODER_LR=8e-6
fi

OUTPUT_DIR="${OUTPUT_DIR_09:-${DEFAULT_OUTPUT}}"
INIT_ARTIFACT="${INIT_ARTIFACT_09:-${DEFAULT_INIT}}"
CALIBRATION_ARTIFACT="${CALIBRATION_ARTIFACT_09:-${DEFAULT_CALIBRATION}}"

if [[ ! -s "${CODE_FILE}" ]]; then
    CODE_FILE="${SCRIPT_DIR}/../src/mdeberta_09_hierarchical_transition.py"
fi
if [[ ! -s "${CODE_FILE}" ]]; then
    echo "Missing experiment-09 model code" >&2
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

INIT_ARGS=()
if [[ "${INIT_ARTIFACT}" != "none" ]]; then
    if [[ ! -s "${INIT_ARTIFACT}/model.safetensors" ]]; then
        echo "Warm-start artifact is missing: ${INIT_ARTIFACT}" >&2
        exit 1
    fi
    INIT_ARGS+=(--init-artifact "${INIT_ARTIFACT}")
    if [[ "${RUN_MODE}" == "validate" ]]; then
        echo "WARNING: a full-data warm start makes validation macro F1 optimistic." >&2
    fi
fi

CALIBRATION_ARGS=()
if [[ "${CALIBRATION_ARTIFACT}" != "none" ]]; then
    if [[ ! -s "${CALIBRATION_ARTIFACT}/hierarchical_config.json" ]]; then
        echo "Calibration artifact is missing: ${CALIBRATION_ARTIFACT}" >&2
        exit 1
    fi
    CALIBRATION_ARGS+=(--calibration-artifact "${CALIBRATION_ARTIFACT}")
fi

EXTRA_ARGS=()
if [[ -n "${LIMIT:-}" ]]; then
    EXTRA_ARGS+=(--limit "${LIMIT}")
fi

mkdir -p "${OUTPUT_DIR}" "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/mdeberta_09_${RUN_MODE}_$(date +%Y%m%d_%H%M%S).log"
PYTHON="${VENV_DIR}/bin/python"

export HF_HOME="${HF_HOME_09:-${PROJECT_DIR}/.cache/huggingface}"
export TOKENIZERS_PARALLELISM=true
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "model=09 mode=${RUN_MODE} output=${OUTPUT_DIR}"
echo "init_artifact=${INIT_ARTIFACT} calibration_artifact=${CALIBRATION_ARTIFACT}"
echo "metric=macro_f1 class_weight=${CLASS_WEIGHT_09:-sqrt_balanced} focal_gamma=${FOCAL_GAMMA_09:-1.5}"
echo "log=${LOG_FILE}"

PYTHONHASHSEED="${SEED_09:-42}" PYTHONUNBUFFERED=1 "${PYTHON}" "${CODE_FILE}" \
    --data-dir "${DATA_DIR}" \
    --mode "${RUN_MODE}" \
    --output-dir "${OUTPUT_DIR}" \
    --experiment-name 09_hierarchical_transition \
    --epochs "${EPOCHS_09:-${DEFAULT_EPOCHS}}" \
    --batch-size "${BATCH_SIZE_09:-2}" \
    --eval-batch-size "${EVAL_BATCH_SIZE_09:-4}" \
    --grad-accumulation "${GRAD_ACCUMULATION_09:-16}" \
    --max-prompt-length "${MAX_PROMPT_LENGTH_09:-192}" \
    --max-history-length "${MAX_HISTORY_LENGTH_09:-384}" \
    --recent-events "${RECENT_EVENTS_09:-12}" \
    --max-actions "${MAX_ACTIONS_09:-6}" \
    --event-dim "${EVENT_DIM_09:-256}" \
    --fusion-dim "${FUSION_DIM_09:-384}" \
    --encoder-lr "${ENCODER_LR_09:-${DEFAULT_ENCODER_LR}}" \
    --head-lr "${HEAD_LR_09:-${DEFAULT_HEAD_LR}}" \
    --weight-decay "${WEIGHT_DECAY_09:-0.01}" \
    --warmup-ratio "${WARMUP_RATIO_09:-0.06}" \
    --label-smoothing "${LABEL_SMOOTHING_09:-0.03}" \
    --class-weight "${CLASS_WEIGHT_09:-sqrt_balanced}" \
    --effective-beta "${EFFECTIVE_BETA_09:-0.9999}" \
    --focal-gamma "${FOCAL_GAMMA_09:-1.5}" \
    --global-aux-weight "${GLOBAL_AUX_WEIGHT_09:-0.2}" \
    --group-loss-weight "${GROUP_LOSS_WEIGHT_09:-0.25}" \
    --within-group-weight "${WITHIN_GROUP_WEIGHT_09:-0.5}" \
    --transition-weight "${TRANSITION_WEIGHT_09:-0.2}" \
    --dropout "${DROPOUT_09:-0.2}" \
    --max-grad-norm "${MAX_GRAD_NORM_09:-1.0}" \
    --precision "${PRECISION_09:-fp16}" \
    --valid-size "${VALID_SIZE_09:-0.2}" \
    --calibration-rounds "${CALIBRATION_ROUNDS_09:-2}" \
    --calibration-max-abs "${CALIBRATION_MAX_ABS_09:-0.6}" \
    --calibration-step "${CALIBRATION_STEP_09:-0.1}" \
    --seed "${SEED_09:-42}" \
    --log-steps "${LOG_STEPS_09:-100}" \
    --num-workers "${NUM_WORKERS_09:-0}" \
    "${INIT_ARGS[@]}" \
    "${CALIBRATION_ARGS[@]}" \
    "${EXTRA_ARGS[@]}" 2>&1 | tee "${LOG_FILE}"

echo "Completed: model=09, mode=${RUN_MODE}"
