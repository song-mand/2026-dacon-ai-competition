#!/usr/bin/env bash
set -Eeuo pipefail

# Experiment 21: model-11-preserving zero-init Transformer attention residual.
# Usage: bash scripts/train_attention_residual_21.sh {cache|validate|train-full|predict}

PROJECT_DIR="${PROJECT_DIR:-/home/soohyun/2026 ai 경진대회}"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv_mdeberta_py311}"
MODE="${1:-validate}"
CODE_FILE="${PROJECT_DIR}/src/attention_residual_21.py"
BASE_MODEL_DIR="${BASE_MODEL_DIR_21:-${PROJECT_DIR}/artifacts/mdeberta_08_recency}"
HEAD_DIR="${HEAD_DIR_21:-${PROJECT_DIR}/artifacts/mdeberta_11_cached_reuse}"
CACHE_PATH="${CACHE_PATH_21:-${PROJECT_DIR}/artifacts/cache/attention_residual_21.safetensors}"
VALIDATION_OUT="${VALIDATION_OUT_21:-${PROJECT_DIR}/artifacts/attention_residual_21_validation.joblib}"
MODEL_OUT="${MODEL_OUT_21:-${PROJECT_DIR}/artifacts/attention_residual_21_full.joblib}"
SUBMISSION_OUT="${SUBMISSION_OUT_21:-${PROJECT_DIR}/output/attention_residual_21_submission.csv}"
LOG_DIR="${PROJECT_DIR}/logs"
PYTHON="${VENV_DIR}/bin/python"

case "${MODE}" in
    cache|validate|train-full|predict) ;;
    *)
        echo "Usage: bash scripts/train_attention_residual_21.sh {cache|validate|train-full|predict}" >&2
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
if [[ "${MODE}" == "cache" || "${MODE}" == "predict" ]]; then
    for required in \
        "${BASE_MODEL_DIR}/model.safetensors" \
        "${BASE_MODEL_DIR}/multimodal_config.json" \
        "${HEAD_DIR}/head.safetensors" \
        "${HEAD_DIR}/cached_head_config.json"; do
        if [[ ! -s "${required}" ]]; then
            echo "Required base artifact is missing: ${required}" >&2
            exit 1
        fi
    done
fi
if [[ "${MODE}" == "validate" ]]; then
    for required in "${CACHE_PATH}" "${CACHE_PATH%.safetensors}.json"; do
        if [[ ! -s "${required}" ]]; then
            echo "Run cache first; missing: ${required}" >&2
            exit 1
        fi
    done
fi
if [[ "${MODE}" == "train-full" && ! -s "${VALIDATION_OUT}" ]]; then
    echo "Run validate first; missing: ${VALIDATION_OUT}" >&2
    exit 1
fi
if [[ "${MODE}" == "predict" ]]; then
    for required in "${MODEL_OUT}" "${DATA_DIR}/test.jsonl" "${DATA_DIR}/sample_submission.csv"; do
        if [[ ! -s "${required}" ]]; then
            echo "Required prediction file is missing: ${required}" >&2
            exit 1
        fi
    done
fi

EXTRA_ARGS=()
if [[ -n "${LIMIT:-}" ]]; then
    EXTRA_ARGS+=(--limit "${LIMIT}")
fi
if [[ "${ALLOW_UNAPPROVED_21:-0}" == "1" ]]; then
    EXTRA_ARGS+=(--allow-unapproved)
fi
if [[ "${CORRECTION_WEIGHT_21:-auto}" != "auto" ]]; then
    EXTRA_ARGS+=(--correction-weight "${CORRECTION_WEIGHT_21}")
fi

mkdir -p "${LOG_DIR}" "$(dirname -- "${CACHE_PATH}")" "$(dirname -- "${VALIDATION_OUT}")" "$(dirname -- "${SUBMISSION_OUT}")"
LOG_FILE="${LOG_DIR}/attention_residual_21_${MODE}_$(date +%Y%m%d_%H%M%S).log"
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=true
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "model=21 mode=${MODE} base=model11 attention_residual=zero_init rf=none"
echo "base_dir=${BASE_MODEL_DIR} head_dir=${HEAD_DIR}"
echo "cache=${CACHE_PATH} validation=${VALIDATION_OUT} output=${MODEL_OUT}"
echo "folds=${FOLDS_21:-5} epochs=${EPOCHS_21:-12} batch=${BATCH_SIZE_21:-512} attention_dim=${ATTENTION_DIM_21:-192}"
echo "protected=${PROTECTED_ACTIONS_21:-edit_file,write_file,respond_only} log=${LOG_FILE}"

PYTHONHASHSEED="${SEED_21:-42}" PYTHONUNBUFFERED=1 "${PYTHON}" "${CODE_FILE}" "${MODE}" \
    --data-dir "${DATA_DIR}" \
    --base-model-dir "${BASE_MODEL_DIR}" \
    --head-dir "${HEAD_DIR}" \
    --cache-path "${CACHE_PATH}" \
    --validation-out "${VALIDATION_OUT}" \
    --model-out "${MODEL_OUT}" \
    --submission-out "${SUBMISSION_OUT}" \
    --max-events "${MAX_EVENTS_21:-6}" \
    --extract-batch-size "${EXTRACT_BATCH_SIZE_21:-8}" \
    --attention-dim "${ATTENTION_DIM_21:-192}" \
    --dropout "${DROPOUT_21:-0.15}" \
    --folds "${FOLDS_21:-5}" \
    --required-positive-folds "${REQUIRED_POSITIVE_FOLDS_21:-4}" \
    --epochs "${EPOCHS_21:-12}" \
    --batch-size "${BATCH_SIZE_21:-512}" \
    --inference-batch-size "${INFERENCE_BATCH_SIZE_21:-2048}" \
    --learning-rate "${LEARNING_RATE_21:-8e-4}" \
    --weight-decay "${WEIGHT_DECAY_21:-1e-3}" \
    --label-smoothing "${LABEL_SMOOTHING_21:-0.02}" \
    --class-weight "${CLASS_WEIGHT_21:-sqrt_balanced}" \
    --inspect-loss-weight "${INSPECT_LOSS_WEIGHT_21:-0.4}" \
    --distill-weight "${DISTILL_WEIGHT_21:-0.05}" \
    --max-grad-norm "${MAX_GRAD_NORM_21:-1.0}" \
    --protected-actions "${PROTECTED_ACTIONS_21:-edit_file,write_file,respond_only}" \
    --calibration-rounds "${CALIBRATION_ROUNDS_21:-2}" \
    --calibration-max-abs "${CALIBRATION_MAX_ABS_21:-0.2}" \
    --calibration-step "${CALIBRATION_STEP_21:-0.05}" \
    --min-oof-gain "${MIN_OOF_GAIN_21:-0.003}" \
    --seed "${SEED_21:-42}" \
    --log-epochs "${LOG_EPOCHS_21:-4}" \
    "${EXTRA_ARGS[@]}" 2>&1 | tee "${LOG_FILE}"

echo "Completed: model=21, mode=${MODE}"
