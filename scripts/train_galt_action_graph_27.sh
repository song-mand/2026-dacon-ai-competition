#!/usr/bin/env bash
set -Eeuo pipefail

# Experiment 27: current-only mDeBERTa + fold-local action graph + MLA.
# Usage: bash scripts/train_galt_action_graph_27.sh {cache|validate|train-full|predict}

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd -- "${SCRIPT_DIR}/.." && pwd)}"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv_mdeberta_py311}"
MODE="${1:-validate}"
CODE_FILE="${PROJECT_DIR}/src/galt_action_graph_27.py"
BASE_MODEL_DIR="${BASE_MODEL_DIR_27:-${PROJECT_DIR}/artifacts/mdeberta_08_recency}"
HEAD_DIR="${HEAD_DIR_27:-${PROJECT_DIR}/artifacts/mdeberta_11_cached_reuse}"
ATTENTION_CACHE="${ATTENTION_CACHE_27:-${PROJECT_DIR}/artifacts/cache/attention_residual_21.safetensors}"
ATTENTION_VALIDATION="${ATTENTION_VALIDATION_27:-${PROJECT_DIR}/artifacts/attention_residual_21_validation.joblib}"
ATTENTION_MODEL="${ATTENTION_MODEL_27:-${PROJECT_DIR}/artifacts/attention_residual_21_full.joblib}"
CURRENT_CACHE="${CURRENT_CACHE_27:-${PROJECT_DIR}/artifacts/cache/galt_current_27.safetensors}"
VALIDATION_OUT="${VALIDATION_OUT_27:-${PROJECT_DIR}/artifacts/galt_action_graph_27_validation.joblib}"
MODEL_OUT="${MODEL_OUT_27:-${PROJECT_DIR}/artifacts/galt_action_graph_27_full.joblib}"
SUBMISSION_OUT="${SUBMISSION_OUT_27:-${PROJECT_DIR}/output/galt_action_graph_27_submission.csv}"
LOG_DIR="${PROJECT_DIR}/logs"
PYTHON="${VENV_DIR}/bin/python"

case "${MODE}" in
    cache|validate|train-full|predict) ;;
    *)
        echo "Usage: bash scripts/train_galt_action_graph_27.sh {cache|validate|train-full|predict}" >&2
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
        "${BASE_MODEL_DIR}/multimodal_config.json" \
        "${BASE_MODEL_DIR}/encoder_config/config.json" \
        "${HEAD_DIR}/head.safetensors" \
        "${HEAD_DIR}/cached_head_config.json"; do
        if [[ ! -s "${required}" ]]; then
            echo "Required base artifact is missing: ${required}" >&2
            exit 1
        fi
    done
    if [[ ! -s "${BASE_MODEL_DIR}/model.safetensors" && ! -s "${BASE_MODEL_DIR}/model_int8.safetensors" ]]; then
        echo "Base checkpoint is missing from: ${BASE_MODEL_DIR}" >&2
        exit 1
    fi
fi
if [[ "${MODE}" == "validate" ]]; then
    for required in \
        "${CURRENT_CACHE}" "${CURRENT_CACHE%.safetensors}.json" \
        "${ATTENTION_CACHE}" "${ATTENTION_CACHE%.safetensors}.json" \
        "${ATTENTION_VALIDATION}"; do
        if [[ ! -s "${required}" ]]; then
            echo "Validation dependency is missing: ${required}" >&2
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
        "${MODEL_OUT}" "${ATTENTION_MODEL}" \
        "${DATA_DIR}/test.jsonl" "${DATA_DIR}/sample_submission.csv"; do
        if [[ ! -s "${required}" ]]; then
            echo "Prediction dependency is missing: ${required}" >&2
            exit 1
        fi
    done
fi

EXTRA_ARGS=()
if [[ -n "${LIMIT:-}" ]]; then
    EXTRA_ARGS+=(--limit "${LIMIT}")
fi
if [[ "${ALLOW_UNAPPROVED_27:-0}" == "1" ]]; then
    EXTRA_ARGS+=(--allow-unapproved)
fi

mkdir -p "${LOG_DIR}" "$(dirname -- "${CURRENT_CACHE}")" "$(dirname -- "${VALIDATION_OUT}")" "$(dirname -- "${SUBMISSION_OUT}")"
LOG_FILE="${LOG_DIR}/galt_action_graph_27_${MODE}_$(date +%Y%m%d_%H%M%S).log"
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=true
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "model=27 mode=${MODE} base=model21 architecture=current_only+action_graph+mla"
echo "base_dir=${BASE_MODEL_DIR} attention_model=${ATTENTION_MODEL}"
echo "current_cache=${CURRENT_CACHE} validation=${VALIDATION_OUT} output=${MODEL_OUT}"
echo "folds=${FOLDS_27:-5} epochs=${EPOCHS_27:-14} batch=${BATCH_SIZE_27:-512} hidden=${HIDDEN_DIM_27:-192}"
echo "max_actions=${MAX_ACTIONS_27:-8} current_max_length=${CURRENT_MAX_LENGTH_27:-256} log=${LOG_FILE}"

PYTHONHASHSEED="${SEED_27:-42}" PYTHONUNBUFFERED=1 "${PYTHON}" "${CODE_FILE}" "${MODE}" \
    --data-dir "${DATA_DIR}" \
    --base-model-dir "${BASE_MODEL_DIR}" \
    --head-dir "${HEAD_DIR}" \
    --attention-cache-path "${ATTENTION_CACHE}" \
    --attention-validation-path "${ATTENTION_VALIDATION}" \
    --attention-model-path "${ATTENTION_MODEL}" \
    --current-cache-path "${CURRENT_CACHE}" \
    --validation-out "${VALIDATION_OUT}" \
    --model-out "${MODEL_OUT}" \
    --submission-out "${SUBMISSION_OUT}" \
    --current-max-length "${CURRENT_MAX_LENGTH_27:-256}" \
    --current-extract-batch-size "${CURRENT_EXTRACT_BATCH_SIZE_27:-16}" \
    --extract-batch-size "${EXTRACT_BATCH_SIZE_27:-8}" \
    --inference-batch-size "${INFERENCE_BATCH_SIZE_27:-2048}" \
    --max-actions "${MAX_ACTIONS_27:-8}" \
    --hidden-dim "${HIDDEN_DIM_27:-192}" \
    --dropout "${DROPOUT_27:-0.15}" \
    --folds "${FOLDS_27:-5}" \
    --required-positive-folds "${REQUIRED_POSITIVE_FOLDS_27:-4}" \
    --epochs "${EPOCHS_27:-14}" \
    --batch-size "${BATCH_SIZE_27:-512}" \
    --learning-rate "${LEARNING_RATE_27:-7e-4}" \
    --weight-decay "${WEIGHT_DECAY_27:-1e-3}" \
    --label-smoothing "${LABEL_SMOOTHING_27:-0.02}" \
    --class-weight "${CLASS_WEIGHT_27:-sqrt_balanced}" \
    --mla-loss-weight "${MLA_LOSS_WEIGHT_27:-0.20}" \
    --hard-negative-weight "${HARD_NEGATIVE_WEIGHT_27:-0.12}" \
    --hard-negative-margin "${HARD_NEGATIVE_MARGIN_27:-0.40}" \
    --distill-weight "${DISTILL_WEIGHT_27:-0.05}" \
    --graph-smoothing "${GRAPH_SMOOTHING_27:-0.25}" \
    --max-grad-norm "${MAX_GRAD_NORM_27:-1.0}" \
    --protected-actions "${PROTECTED_ACTIONS_27:-edit_file,write_file,respond_only}" \
    --calibration-rounds "${CALIBRATION_ROUNDS_27:-2}" \
    --calibration-max-abs "${CALIBRATION_MAX_ABS_27:-0.2}" \
    --calibration-step "${CALIBRATION_STEP_27:-0.05}" \
    --min-oof-gain "${MIN_OOF_GAIN_27:-0.002}" \
    --seed "${SEED_27:-42}" \
    --log-epochs "${LOG_EPOCHS_27:-4}" \
    "${EXTRA_ARGS[@]}" 2>&1 | tee "${LOG_FILE}"

echo "Completed: model=27, mode=${MODE}"
