#!/usr/bin/env bash
set -Eeuo pipefail

# Experiment 10: single-encoder + OVR asymmetric loss + class prototypes.
#
# Fast full-data warm start (recommended first run):
#   bash scripts/train_mdeberta_macro_f1.sh train-full
#
# Unbiased session validation from the public base encoder:
#   bash scripts/train_mdeberta_macro_f1.sh validate

PROJECT_DIR="${PROJECT_DIR:-/home/soohyun/2026 ai 경진대회}"
CODE_DIR="${CODE_DIR:-${PROJECT_DIR}/src}"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv_mdeberta_py311}"
RUN_MODE="${1:-train-full}"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CODE_FILE="${CODE_DIR}/mdeberta_10_macro_f1.py"
LOG_DIR="${PROJECT_DIR}/logs"

if [[ "${RUN_MODE}" != "validate" && "${RUN_MODE}" != "train-full" ]]; then
    echo "Usage: bash scripts/train_mdeberta_macro_f1.sh {validate|train-full}" >&2
    exit 2
fi
if [[ "${RUN_MODE}" == "validate" ]]; then
    DEFAULT_INIT="none"
    DEFAULT_CALIBRATION="none"
    DEFAULT_OUTPUT="${PROJECT_DIR}/artifacts/mdeberta_10_validate"
    DEFAULT_EPOCHS=3
    DEFAULT_ENCODER_LR=2e-5
    DEFAULT_HEAD_LR=3e-4
else
    VALIDATED_10="${PROJECT_DIR}/artifacts/mdeberta_10_validate"
    if [[ -s "${VALIDATED_10}/model.safetensors" && -s "${VALIDATED_10}/macro_f1_config.json" ]]; then
        DEFAULT_INIT="${VALIDATED_10}"
        DEFAULT_CALIBRATION="${VALIDATED_10}"
        DEFAULT_HEAD_LR=1e-4
    else
        DEFAULT_INIT="${PROJECT_DIR}/artifacts/mdeberta_08_recency"
        DEFAULT_CALIBRATION="none"
        DEFAULT_HEAD_LR=2e-4
    fi
    DEFAULT_OUTPUT="${PROJECT_DIR}/artifacts/mdeberta_10_macro_f1"
    DEFAULT_EPOCHS=1
    DEFAULT_ENCODER_LR=8e-6
fi

OUTPUT_DIR="${OUTPUT_DIR_10:-${DEFAULT_OUTPUT}}"
INIT_ARTIFACT="${INIT_ARTIFACT_10:-${DEFAULT_INIT}}"
CALIBRATION_ARTIFACT="${CALIBRATION_ARTIFACT_10:-${DEFAULT_CALIBRATION}}"

if [[ ! -s "${CODE_FILE}" ]]; then
    CODE_FILE="${SCRIPT_DIR}/../src/mdeberta_10_macro_f1.py"
fi
if [[ ! -s "${CODE_FILE}" ]]; then
    echo "Missing experiment-10 model code" >&2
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
        echo "WARNING: full-data warm start makes validation Macro F1 optimistic." >&2
    fi
fi

CALIBRATION_ARGS=()
if [[ "${CALIBRATION_ARTIFACT}" != "none" ]]; then
    if [[ ! -s "${CALIBRATION_ARTIFACT}/macro_f1_config.json" ]]; then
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
LOG_FILE="${LOG_DIR}/mdeberta_10_${RUN_MODE}_$(date +%Y%m%d_%H%M%S).log"
PYTHON="${VENV_DIR}/bin/python"

export HF_HOME="${HF_HOME_10:-${PROJECT_DIR}/.cache/huggingface}"
export TOKENIZERS_PARALLELISM=true
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "model=10 mode=${RUN_MODE} output=${OUTPUT_DIR}"
echo "init_artifact=${INIT_ARTIFACT} calibration_artifact=${CALIBRATION_ARTIFACT}"
echo "metric=macro_f1 class_weight=${CLASS_WEIGHT_10:-sqrt_balanced} focal_gamma=${FOCAL_GAMMA_10:-1.5}"
echo "log=${LOG_FILE}"

PYTHONHASHSEED="${SEED_10:-42}" PYTHONUNBUFFERED=1 "${PYTHON}" "${CODE_FILE}" \
    --data-dir "${DATA_DIR}" \
    --mode "${RUN_MODE}" \
    --output-dir "${OUTPUT_DIR}" \
    --experiment-name 10_single_encoder_macro_f1 \
    --epochs "${EPOCHS_10:-${DEFAULT_EPOCHS}}" \
    --batch-size "${BATCH_SIZE_10:-4}" \
    --eval-batch-size "${EVAL_BATCH_SIZE_10:-8}" \
    --grad-accumulation "${GRAD_ACCUMULATION_10:-8}" \
    --max-length "${MAX_LENGTH_10:-512}" \
    --recent-events "${RECENT_EVENTS_10:-6}" \
    --max-actions "${MAX_ACTIONS_10:-6}" \
    --encoder-lr "${ENCODER_LR_10:-${DEFAULT_ENCODER_LR}}" \
    --head-lr "${HEAD_LR_10:-${DEFAULT_HEAD_LR}}" \
    --weight-decay "${WEIGHT_DECAY_10:-0.01}" \
    --warmup-ratio "${WARMUP_RATIO_10:-0.03}" \
    --label-smoothing "${LABEL_SMOOTHING_10:-0.03}" \
    --class-weight "${CLASS_WEIGHT_10:-sqrt_balanced}" \
    --effective-beta "${EFFECTIVE_BETA_10:-0.9999}" \
    --focal-gamma "${FOCAL_GAMMA_10:-1.5}" \
    --global-aux-weight "${GLOBAL_AUX_WEIGHT_10:-0.2}" \
    --ovr-loss-weight "${OVR_LOSS_WEIGHT_10:-0.5}" \
    --prototype-loss-weight "${PROTOTYPE_LOSS_WEIGHT_10:-0.1}" \
    --group-loss-weight "${GROUP_LOSS_WEIGHT_10:-0.15}" \
    --ovr-positive-weight-cap "${OVR_POSITIVE_WEIGHT_CAP_10:-5.0}" \
    --asl-gamma-positive "${ASL_GAMMA_POSITIVE_10:-1.0}" \
    --asl-gamma-negative "${ASL_GAMMA_NEGATIVE_10:-4.0}" \
    --asl-clip "${ASL_CLIP_10:-0.05}" \
    --dropout "${DROPOUT_10:-0.2}" \
    --max-grad-norm "${MAX_GRAD_NORM_10:-1.0}" \
    --precision "${PRECISION_10:-fp16}" \
    --valid-size "${VALID_SIZE_10:-0.2}" \
    --calibration-rounds "${CALIBRATION_ROUNDS_10:-2}" \
    --calibration-max-abs "${CALIBRATION_MAX_ABS_10:-0.6}" \
    --calibration-step "${CALIBRATION_STEP_10:-0.1}" \
    --seed "${SEED_10:-42}" \
    --log-steps "${LOG_STEPS_10:-100}" \
    --num-workers "${NUM_WORKERS_10:-0}" \
    "${INIT_ARGS[@]}" \
    "${CALIBRATION_ARGS[@]}" \
    "${EXTRA_ARGS[@]}" 2>&1 | tee "${LOG_FILE}"

echo "Completed: model=10, mode=${RUN_MODE}"
