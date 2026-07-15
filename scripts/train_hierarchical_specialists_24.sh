#!/usr/bin/env bash
set -Eeuo pipefail

# Experiment 24: routing-preserving conditional specialists over model 21.
# Usage: bash scripts/train_hierarchical_specialists_24.sh {validate|train-full|predict}

PROJECT_DIR="${PROJECT_DIR:-/home/soohyun/2026 ai 경진대회}"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv_mdeberta_py311}"
MODE="${1:-validate}"
CODE_FILE="${PROJECT_DIR}/src/hierarchical_specialists_24.py"
BASE_MODEL_DIR="${BASE_MODEL_DIR_24:-${PROJECT_DIR}/artifacts/mdeberta_08_recency}"
HEAD_DIR="${HEAD_DIR_24:-${PROJECT_DIR}/artifacts/mdeberta_11_cached_reuse}"
RAW_CACHE="${RAW_CACHE_24:-${PROJECT_DIR}/artifacts/cache/attention_residual_21.safetensors}"
BASE21_VALIDATION="${BASE21_VALIDATION_24:-${PROJECT_DIR}/artifacts/attention_residual_21_validation.joblib}"
BASE21_MODEL="${BASE21_MODEL_24:-${PROJECT_DIR}/artifacts/attention_residual_21_full.joblib}"
VALIDATION_OUT="${VALIDATION_OUT_24:-${PROJECT_DIR}/artifacts/hierarchical_specialists_24_validation.joblib}"
MODEL_OUT="${MODEL_OUT_24:-${PROJECT_DIR}/artifacts/hierarchical_specialists_24_full.joblib}"
SUBMISSION_OUT="${SUBMISSION_OUT_24:-${PROJECT_DIR}/output/hierarchical_specialists_24_submission.csv}"
LOG_DIR="${PROJECT_DIR}/logs"
PYTHON="${VENV_DIR}/bin/python"

case "${MODE}" in
    validate|train-full|predict) ;;
    *)
        echo "Usage: bash scripts/train_hierarchical_specialists_24.sh {validate|train-full|predict}" >&2
        exit 2
        ;;
esac
for required in "${CODE_FILE}" "${DATA_DIR}/train.jsonl" "${DATA_DIR}/train_labels.csv"; do
    if [[ ! -s "${required}" ]]; then
        echo "Required file is missing or empty: ${required}" >&2
        exit 1
    fi
done
if [[ ! -x "${PYTHON}" ]]; then
    echo "Missing Python environment: ${VENV_DIR}" >&2
    exit 1
fi
if [[ "${MODE}" == "validate" ]]; then
    for required in \
        "${RAW_CACHE}" \
        "${RAW_CACHE%.safetensors}.json" \
        "${BASE21_VALIDATION}"; do
        if [[ ! -s "${required}" ]]; then
            echo "Required validation artifact is missing: ${required}" >&2
            exit 1
        fi
    done
fi
if [[ "${MODE}" == "train-full" && ! -s "${VALIDATION_OUT}" ]]; then
    echo "Run validate first; missing: ${VALIDATION_OUT}" >&2
    exit 1
fi
if [[ "${MODE}" == "predict" ]]; then
    for required in \
        "${BASE_MODEL_DIR}/model.safetensors" \
        "${BASE_MODEL_DIR}/multimodal_config.json" \
        "${HEAD_DIR}/head.safetensors" \
        "${HEAD_DIR}/cached_head_config.json" \
        "${BASE21_MODEL}" \
        "${MODEL_OUT}" \
        "${DATA_DIR}/test.jsonl" \
        "${DATA_DIR}/sample_submission.csv"; do
        if [[ ! -s "${required}" ]]; then
            echo "Required prediction artifact is missing: ${required}" >&2
            exit 1
        fi
    done
fi
if [[ -n "${LIMIT:-}" ]]; then
    echo "LIMIT is intentionally disabled because experiment 24 reconstructs fixed full OOF folds" >&2
    exit 2
fi

EXTRA_ARGS=()
if [[ "${ALLOW_UNAPPROVED_24:-0}" == "1" ]]; then
    EXTRA_ARGS+=(--allow-unapproved)
fi

mkdir -p "${LOG_DIR}" "$(dirname -- "${VALIDATION_OUT}")" "$(dirname -- "${SUBMISSION_OUT}")"
LOG_FILE="${LOG_DIR}/hierarchical_specialists_24_${MODE}_$(date +%Y%m%d_%H%M%S).log"
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=true
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "model=24 mode=${MODE} base=model21 routing=frozen conditional_specialists=3"
echo "groups=inspect4,execute3,decision3 untouched=edit_file,write_file,apply_patch,respond_only"
echo "raw_cache=${RAW_CACHE} validation=${VALIDATION_OUT} output=${MODEL_OUT}"
echo "folds=${FOLDS_24:-5} epochs=${EPOCHS_24:-12} batch=${BATCH_SIZE_24:-512} hidden=${HIDDEN_DIM_24:-128}"
echo "log=${LOG_FILE}"

PYTHONHASHSEED="${SEED_24:-42}" PYTHONUNBUFFERED=1 "${PYTHON}" "${CODE_FILE}" "${MODE}" \
    --data-dir "${DATA_DIR}" \
    --base-model-dir "${BASE_MODEL_DIR}" \
    --head-dir "${HEAD_DIR}" \
    --raw-cache "${RAW_CACHE}" \
    --base21-validation "${BASE21_VALIDATION}" \
    --base21-model "${BASE21_MODEL}" \
    --validation-out "${VALIDATION_OUT}" \
    --model-out "${MODEL_OUT}" \
    --submission-out "${SUBMISSION_OUT}" \
    --hidden-dim "${HIDDEN_DIM_24:-128}" \
    --dropout "${DROPOUT_24:-0.15}" \
    --folds "${FOLDS_24:-5}" \
    --required-positive-folds "${REQUIRED_POSITIVE_FOLDS_24:-4}" \
    --epochs "${EPOCHS_24:-12}" \
    --batch-size "${BATCH_SIZE_24:-512}" \
    --inference-batch-size "${INFERENCE_BATCH_SIZE_24:-2048}" \
    --extract-batch-size "${EXTRACT_BATCH_SIZE_24:-8}" \
    --learning-rate "${LEARNING_RATE_24:-8e-4}" \
    --weight-decay "${WEIGHT_DECAY_24:-1e-3}" \
    --label-smoothing "${LABEL_SMOOTHING_24:-0.02}" \
    --class-weight "${CLASS_WEIGHT_24:-sqrt_balanced}" \
    --distill-weight "${DISTILL_WEIGHT_24:-0.08}" \
    --max-grad-norm "${MAX_GRAD_NORM_24:-1.0}" \
    --calibration-rounds "${CALIBRATION_ROUNDS_24:-1}" \
    --calibration-max-abs "${CALIBRATION_MAX_ABS_24:-0.15}" \
    --calibration-step "${CALIBRATION_STEP_24:-0.05}" \
    --min-oof-gain "${MIN_OOF_GAIN_24:-0.003}" \
    --seed "${SEED_24:-42}" \
    --log-epochs "${LOG_EPOCHS_24:-3}" \
    "${EXTRA_ARGS[@]}" 2>&1 | tee "${LOG_FILE}"

echo "Completed: model=24, mode=${MODE}"
