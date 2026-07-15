#!/usr/bin/env bash
set -Eeuo pipefail

# Experiment 18: conditional confusion-pair reranker over cached model 11.
# Usage: bash scripts/train_reranker_18.sh {validate|train-full|predict}

PROJECT_DIR="${PROJECT_DIR:-/home/soohyun/2026 ai 경진대회}"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv_mdeberta_py311}"
MODE="${1:-validate}"
CODE_FILE="${PROJECT_DIR}/src/reranker_18_conditional.py"
CACHE_PATH="${CACHE_PATH_18:-${PROJECT_DIR}/artifacts/fusion_cache_08.safetensors}"
HEAD_DIR="${HEAD_DIR_18:-${PROJECT_DIR}/artifacts/mdeberta_11_cached_reuse}"
BASE_MODEL_DIR="${BASE_MODEL_DIR_18:-${PROJECT_DIR}/artifacts/mdeberta_08_recency}"
LR_MODEL_PATH="${LR_MODEL_PATH_18:-${PROJECT_DIR}/artifacts/lr_05_context_tfidf.joblib}"
VALIDATION_OUT="${VALIDATION_OUT_18:-${PROJECT_DIR}/artifacts/reranker_18_validation.joblib}"
MODEL_OUT="${MODEL_OUT_18:-${PROJECT_DIR}/artifacts/reranker_18_full.joblib}"
SUBMISSION_OUT="${SUBMISSION_OUT_18:-${PROJECT_DIR}/output/reranker_18_submission.csv}"
LOG_DIR="${PROJECT_DIR}/logs"
PYTHON="${VENV_DIR}/bin/python"

case "${MODE}" in
    validate|train-full|predict) ;;
    *)
        echo "Usage: bash scripts/train_reranker_18.sh {validate|train-full|predict}" >&2
        exit 2
        ;;
esac
for required in \
    "${CODE_FILE}" \
    "${DATA_DIR}/train.jsonl" \
    "${DATA_DIR}/train_labels.csv" \
    "${LR_MODEL_PATH}"; do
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
        "${CACHE_PATH}" \
        "${CACHE_PATH%.safetensors}.json" \
        "${HEAD_DIR}/head.safetensors" \
        "${HEAD_DIR}/cached_head_config.json"; do
        if [[ ! -s "${required}" ]]; then
            echo "Required validation artifact is missing: ${required}" >&2
            exit 1
        fi
    done
elif [[ "${MODE}" == "train-full" ]]; then
    if [[ ! -s "${VALIDATION_OUT}" ]]; then
        echo "Run validate first; missing: ${VALIDATION_OUT}" >&2
        exit 1
    fi
else
    for required in \
        "${MODEL_OUT}" \
        "${BASE_MODEL_DIR}/model.safetensors" \
        "${BASE_MODEL_DIR}/multimodal_config.json" \
        "${HEAD_DIR}/head.safetensors" \
        "${HEAD_DIR}/cached_head_config.json" \
        "${DATA_DIR}/test.jsonl" \
        "${DATA_DIR}/sample_submission.csv"; do
        if [[ ! -s "${required}" ]]; then
            echo "Required prediction artifact is missing: ${required}" >&2
            exit 1
        fi
    done
fi

EXTRA_ARGS=()
if [[ -n "${LIMIT:-}" ]]; then
    EXTRA_ARGS+=(--limit "${LIMIT}")
fi
if [[ "${ALLOW_UNAPPROVED_18:-0}" == "1" ]]; then
    EXTRA_ARGS+=(--allow-unapproved)
fi
if [[ "${CORRECTION_WEIGHT_18:-auto}" != "auto" ]]; then
    EXTRA_ARGS+=(--correction-weight "${CORRECTION_WEIGHT_18}")
fi

mkdir -p "${LOG_DIR}" "$(dirname -- "${VALIDATION_OUT}")" "$(dirname -- "${MODEL_OUT}")"
LOG_FILE="${LOG_DIR}/reranker_18_${MODE}_$(date +%Y%m%d_%H%M%S).log"
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=true

echo "model=18 mode=${MODE} transformer_training=none base=model11"
echo "cache=${CACHE_PATH} head=${HEAD_DIR} lr_features=${LR_MODEL_PATH}"
echo "validation=${VALIDATION_OUT} output=${MODEL_OUT}"
echo "log=${LOG_FILE}"

PYTHONHASHSEED="${SEED_18:-42}" PYTHONUNBUFFERED=1 "${PYTHON}" "${CODE_FILE}" "${MODE}" \
    --data-dir "${DATA_DIR}" \
    --cache-path "${CACHE_PATH}" \
    --head-dir "${HEAD_DIR}" \
    --base-model-dir "${BASE_MODEL_DIR}" \
    --lr-model-path "${LR_MODEL_PATH}" \
    --validation-out "${VALIDATION_OUT}" \
    --model-out "${MODEL_OUT}" \
    --submission-out "${SUBMISSION_OUT}" \
    --valid-size "${VALID_SIZE_18:-0.20}" \
    --audit-fraction "${AUDIT_FRACTION_18:-0.50}" \
    --expert-c "${EXPERT_C_18:-2.5}" \
    --solver "${SOLVER_18:-lbfgs}" \
    --max-iter "${MAX_ITER_18:-250}" \
    --tol "${TOL_18:-1e-4}" \
    --head-batch-size "${HEAD_BATCH_SIZE_18:-4096}" \
    --inference-batch-size "${INFERENCE_BATCH_SIZE_18:-8}" \
    --alpha-grid "${ALPHA_GRID_18:-0.25,0.5,0.75,1.0,1.5,2.0,3.0}" \
    --expert-margin-grid "${EXPERT_MARGIN_GRID_18:-0.0,0.05,0.10,0.15,0.20,0.25}" \
    --base-margin-grid "${BASE_MARGIN_GRID_18:-0.03,0.05,0.08,0.12,0.20,0.35,1.0}" \
    --min-pair-support "${MIN_PAIR_SUPPORT_18:-80}" \
    --min-overrides "${MIN_OVERRIDES_18:-15}" \
    --min-net-gain "${MIN_NET_GAIN_18:-2}" \
    --min-pair-macro-gain "${MIN_PAIR_MACRO_GAIN_18:-0.0002}" \
    --min-audit-gain "${MIN_AUDIT_GAIN_18:-0.01}" \
    --protected-actions "${PROTECTED_ACTIONS_18:-edit_file,write_file,respond_only}" \
    --seed "${SEED_18:-42}" \
    "${EXTRA_ARGS[@]}" 2>&1 | tee "${LOG_FILE}"

echo "Completed: model=18, mode=${MODE}"
