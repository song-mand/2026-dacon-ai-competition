#!/usr/bin/env bash
set -Eeuo pipefail

# Experiment 23: shared-mDeBERTa normalized-current-prompt dual view.
# Usage: bash scripts/train_dual_view_23.sh {cache|validate|train-full|predict}

PROJECT_DIR="${PROJECT_DIR:-/home/soohyun/2026 ai 경진대회}"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv_mdeberta_py311}"
MODE="${1:-validate}"
CODE_FILE="${PROJECT_DIR}/src/dual_view_23.py"
BASE_MODEL_DIR="${BASE_MODEL_DIR_23:-${PROJECT_DIR}/artifacts/mdeberta_08_recency}"
HEAD_DIR="${HEAD_DIR_23:-${PROJECT_DIR}/artifacts/mdeberta_11_cached_reuse}"
RAW_CACHE="${RAW_CACHE_23:-${PROJECT_DIR}/artifacts/cache/attention_residual_21.safetensors}"
NORM_CACHE="${NORM_CACHE_23:-${PROJECT_DIR}/artifacts/cache/dual_view_23_normalized.safetensors}"
BASE21_VALIDATION="${BASE21_VALIDATION_23:-${PROJECT_DIR}/artifacts/attention_residual_21_validation.joblib}"
BASE21_MODEL="${BASE21_MODEL_23:-${PROJECT_DIR}/artifacts/attention_residual_21_full.joblib}"
VALIDATION_OUT="${VALIDATION_OUT_23:-${PROJECT_DIR}/artifacts/dual_view_23_validation.joblib}"
MODEL_OUT="${MODEL_OUT_23:-${PROJECT_DIR}/artifacts/dual_view_23_full.joblib}"
SUBMISSION_OUT="${SUBMISSION_OUT_23:-${PROJECT_DIR}/output/dual_view_23_submission.csv}"
LOG_DIR="${PROJECT_DIR}/logs"
PYTHON="${VENV_DIR}/bin/python"

case "${MODE}" in
    cache|validate|train-full|predict) ;;
    *)
        echo "Usage: bash scripts/train_dual_view_23.sh {cache|validate|train-full|predict}" >&2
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
        "${BASE_MODEL_DIR}/multimodal_config.json"; do
        if [[ ! -s "${required}" ]]; then
            echo "Required base artifact is missing: ${required}" >&2
            exit 1
        fi
    done
fi
if [[ "${MODE}" == "validate" ]]; then
    for required in \
        "${RAW_CACHE}" \
        "${RAW_CACHE%.safetensors}.json" \
        "${NORM_CACHE}" \
        "${NORM_CACHE%.safetensors}.json" \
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
        "${HEAD_DIR}/head.safetensors" \
        "${HEAD_DIR}/cached_head_config.json" \
        "${BASE21_MODEL}" \
        "${MODEL_OUT}" \
        "${DATA_DIR}/test.jsonl" \
        "${DATA_DIR}/sample_submission.csv"; do
        if [[ ! -s "${required}" ]]; then
            echo "Required prediction file is missing: ${required}" >&2
            exit 1
        fi
    done
fi

EXTRA_ARGS=()
if [[ -n "${LIMIT:-}" ]]; then
    EXTRA_ARGS+=(--limit "${LIMIT}")
    if [[ "${MODE}" != "cache" ]]; then
        echo "LIMIT is supported only for the cache smoke test in experiment 23" >&2
        exit 2
    fi
    if [[ -z "${NORM_CACHE_23:-}" ]]; then
        NORM_CACHE="${PROJECT_DIR}/artifacts/cache/dual_view_23_limit${LIMIT}.safetensors"
    fi
fi
if [[ "${ALLOW_UNAPPROVED_23:-0}" == "1" ]]; then
    EXTRA_ARGS+=(--allow-unapproved)
fi

mkdir -p \
    "${LOG_DIR}" \
    "$(dirname -- "${NORM_CACHE}")" \
    "$(dirname -- "${VALIDATION_OUT}")" \
    "$(dirname -- "${SUBMISSION_OUT}")"
LOG_FILE="${LOG_DIR}/dual_view_23_${MODE}_$(date +%Y%m%d_%H%M%S).log"
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=true
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "model=23 mode=${MODE} base=model21 normalized_view=current_prompt_only"
echo "base_dir=${BASE_MODEL_DIR} head_dir=${HEAD_DIR}"
echo "raw_cache=${RAW_CACHE} norm_cache=${NORM_CACHE}"
echo "validation=${VALIDATION_OUT} output=${MODEL_OUT}"
echo "folds=${FOLDS_23:-5} epochs=${EPOCHS_23:-10} batch=${BATCH_SIZE_23:-512} view_dim=${VIEW_DIM_23:-192}"
echo "normalized_max_length=${NORMALIZED_MAX_LENGTH_23:-192} protected=${PROTECTED_ACTIONS_23:-edit_file,write_file,respond_only}"
echo "log=${LOG_FILE}"

PYTHONHASHSEED="${SEED_23:-42}" PYTHONUNBUFFERED=1 "${PYTHON}" "${CODE_FILE}" "${MODE}" \
    --data-dir "${DATA_DIR}" \
    --base-model-dir "${BASE_MODEL_DIR}" \
    --head-dir "${HEAD_DIR}" \
    --raw-cache "${RAW_CACHE}" \
    --norm-cache "${NORM_CACHE}" \
    --base21-validation "${BASE21_VALIDATION}" \
    --base21-model "${BASE21_MODEL}" \
    --validation-out "${VALIDATION_OUT}" \
    --model-out "${MODEL_OUT}" \
    --submission-out "${SUBMISSION_OUT}" \
    --normalized-max-length "${NORMALIZED_MAX_LENGTH_23:-192}" \
    --extract-batch-size "${EXTRACT_BATCH_SIZE_23:-16}" \
    --view-dim "${VIEW_DIM_23:-192}" \
    --dropout "${DROPOUT_23:-0.15}" \
    --folds "${FOLDS_23:-5}" \
    --required-positive-folds "${REQUIRED_POSITIVE_FOLDS_23:-4}" \
    --epochs "${EPOCHS_23:-10}" \
    --batch-size "${BATCH_SIZE_23:-512}" \
    --inference-batch-size "${INFERENCE_BATCH_SIZE_23:-2048}" \
    --learning-rate "${LEARNING_RATE_23:-8e-4}" \
    --weight-decay "${WEIGHT_DECAY_23:-1e-3}" \
    --label-smoothing "${LABEL_SMOOTHING_23:-0.02}" \
    --class-weight "${CLASS_WEIGHT_23:-sqrt_balanced}" \
    --normalized-aux-weight "${NORMALIZED_AUX_WEIGHT_23:-0.20}" \
    --inspect-loss-weight "${INSPECT_LOSS_WEIGHT_23:-0.30}" \
    --distill-weight "${DISTILL_WEIGHT_23:-0.08}" \
    --max-grad-norm "${MAX_GRAD_NORM_23:-1.0}" \
    --protected-actions "${PROTECTED_ACTIONS_23:-edit_file,write_file,respond_only}" \
    --calibration-rounds "${CALIBRATION_ROUNDS_23:-2}" \
    --calibration-max-abs "${CALIBRATION_MAX_ABS_23:-0.2}" \
    --calibration-step "${CALIBRATION_STEP_23:-0.05}" \
    --min-oof-gain "${MIN_OOF_GAIN_23:-0.002}" \
    --seed "${SEED_23:-42}" \
    --log-epochs "${LOG_EPOCHS_23:-2}" \
    "${EXTRA_ARGS[@]}" 2>&1 | tee "${LOG_FILE}"

echo "Completed: model=23, mode=${MODE}"
