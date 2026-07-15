#!/usr/bin/env bash
set -Eeuo pipefail

# Experiment 26: field-separated sparse n-grams + nested confidence gate.
# Usage: bash scripts/train_sparse_confidence_gate_26.sh {validate|train-full|predict}

PROJECT_DIR="${PROJECT_DIR:-/home/soohyun/2026 ai 경진대회}"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv_mdeberta_py311}"
MODE="${1:-validate}"
CODE_FILE="${PROJECT_DIR}/src/sparse_confidence_gate_26.py"
BASE_MODEL_DIR="${BASE_MODEL_DIR_26:-${PROJECT_DIR}/artifacts/mdeberta_08_recency}"
HEAD_DIR="${HEAD_DIR_26:-${PROJECT_DIR}/artifacts/mdeberta_11_cached_reuse}"
RAW_CACHE="${RAW_CACHE_26:-${PROJECT_DIR}/artifacts/cache/attention_residual_21.safetensors}"
BASE21_VALIDATION="${BASE21_VALIDATION_26:-${PROJECT_DIR}/artifacts/attention_residual_21_validation.joblib}"
BASE21_MODEL="${BASE21_MODEL_26:-${PROJECT_DIR}/artifacts/attention_residual_21_full.joblib}"
VALIDATION_OUT="${VALIDATION_OUT_26:-${PROJECT_DIR}/artifacts/sparse_confidence_gate_26_validation.joblib}"
MODEL_OUT="${MODEL_OUT_26:-${PROJECT_DIR}/artifacts/sparse_confidence_gate_26_full.joblib}"
SUBMISSION_OUT="${SUBMISSION_OUT_26:-${PROJECT_DIR}/output/sparse_confidence_gate_26_submission.csv}"
LOG_DIR="${PROJECT_DIR}/logs"
PYTHON="${VENV_DIR}/bin/python"

case "${MODE}" in
    validate|train-full|predict) ;;
    *)
        echo "Usage: bash scripts/train_sparse_confidence_gate_26.sh {validate|train-full|predict}" >&2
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
    for required in "${RAW_CACHE}" "${RAW_CACHE%.safetensors}.json" "${BASE21_VALIDATION}"; do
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

EXTRA_ARGS=()
if [[ "${ALLOW_UNAPPROVED_26:-0}" == "1" ]]; then
    EXTRA_ARGS+=(--allow-unapproved)
fi

mkdir -p "${LOG_DIR}" "$(dirname -- "${VALIDATION_OUT}")" "$(dirname -- "${SUBMISSION_OUT}")"
LOG_FILE="${LOG_DIR}/sparse_confidence_gate_26_${MODE}_$(date +%Y%m%d_%H%M%S).log"
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=true

echo "model=26 mode=${MODE} base=model21 expert=field_sparse_linearsvc"
echo "views=prompt_word,prompt_char,history_word,history_char retrieval=disabled"
echo "validation=${VALIDATION_OUT} model_out=${MODEL_OUT}"
echo "features=${PROMPT_WORD_FEATURES_26:-100000},${PROMPT_CHAR_FEATURES_26:-120000},${HISTORY_WORD_FEATURES_26:-80000},${HISTORY_CHAR_FEATURES_26:-80000}"
echo "log=${LOG_FILE}"

PYTHONHASHSEED="${SEED_26:-42}" PYTHONUNBUFFERED=1 "${PYTHON}" "${CODE_FILE}" "${MODE}" \
    --data-dir "${DATA_DIR}" \
    --base-model-dir "${BASE_MODEL_DIR}" \
    --head-dir "${HEAD_DIR}" \
    --raw-cache "${RAW_CACHE}" \
    --base21-validation "${BASE21_VALIDATION}" \
    --base21-model "${BASE21_MODEL}" \
    --validation-out "${VALIDATION_OUT}" \
    --model-out "${MODEL_OUT}" \
    --submission-out "${SUBMISSION_OUT}" \
    --recent-events "${RECENT_EVENTS_26:-8}" \
    --min-df "${MIN_DF_26:-2}" \
    --prompt-word-features "${PROMPT_WORD_FEATURES_26:-100000}" \
    --prompt-char-features "${PROMPT_CHAR_FEATURES_26:-120000}" \
    --history-word-features "${HISTORY_WORD_FEATURES_26:-80000}" \
    --history-char-features "${HISTORY_CHAR_FEATURES_26:-80000}" \
    --prompt-word-weight "${PROMPT_WORD_WEIGHT_26:-1.0}" \
    --prompt-char-weight "${PROMPT_CHAR_WEIGHT_26:-0.8}" \
    --history-word-weight "${HISTORY_WORD_WEIGHT_26:-0.65}" \
    --history-char-weight "${HISTORY_CHAR_WEIGHT_26:-0.45}" \
    --sparse-c "${SPARSE_C_26:-2.0}" \
    --sparse-class-weight "${SPARSE_CLASS_WEIGHT_26:-balanced}" \
    --sparse-max-iter "${SPARSE_MAX_ITER_26:-3000}" \
    --sparse-tol "${SPARSE_TOL_26:-1e-4}" \
    --gate-c "${GATE_C_26:-0.5}" \
    --gate-max-iter "${GATE_MAX_ITER_26:-500}" \
    --gate-tol "${GATE_TOL_26:-1e-4}" \
    --gate-threshold-grid "${GATE_THRESHOLD_GRID_26:-0.50,0.55,0.60,0.65,0.70,0.75,0.80,0.85,0.90,0.95}" \
    --gate-calibration-rounds "${GATE_CALIBRATION_ROUNDS_26:-2}" \
    --min-class-overrides "${MIN_CLASS_OVERRIDES_26:-20}" \
    --min-class-net-gain "${MIN_CLASS_NET_GAIN_26:-3}" \
    --protected-actions "${PROTECTED_ACTIONS_26:-edit_file,write_file,respond_only}" \
    --required-positive-folds "${REQUIRED_POSITIVE_FOLDS_26:-4}" \
    --min-oof-gain "${MIN_OOF_GAIN_26:-0.003}" \
    --extract-batch-size "${EXTRACT_BATCH_SIZE_26:-8}" \
    --inference-batch-size "${INFERENCE_BATCH_SIZE_26:-2048}" \
    --seed "${SEED_26:-42}" \
    "${EXTRA_ARGS[@]}" 2>&1 | tee "${LOG_FILE}"

echo "Completed: model=26, mode=${MODE}"
