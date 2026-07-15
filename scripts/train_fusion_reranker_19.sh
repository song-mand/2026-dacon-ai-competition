#!/usr/bin/env bash
set -Eeuo pipefail

# Experiment 19: 5-fold stable pair MLPs over cached model-11 fusion vectors.
# Usage: bash scripts/train_fusion_reranker_19.sh {validate|train-full|predict}

PROJECT_DIR="${PROJECT_DIR:-/home/soohyun/2026 ai 경진대회}"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv_mdeberta_py311}"
MODE="${1:-validate}"
CODE_FILE="${PROJECT_DIR}/src/fusion_reranker_19.py"
CACHE_PATH="${CACHE_PATH_19:-${PROJECT_DIR}/artifacts/fusion_cache_08.safetensors}"
HEAD_DIR="${HEAD_DIR_19:-${PROJECT_DIR}/artifacts/mdeberta_11_cached_reuse}"
BASE_MODEL_DIR="${BASE_MODEL_DIR_19:-${PROJECT_DIR}/artifacts/mdeberta_08_recency}"
VALIDATION_OUT="${VALIDATION_OUT_19:-${PROJECT_DIR}/artifacts/fusion_reranker_19_validation.joblib}"
MODEL_OUT="${MODEL_OUT_19:-${PROJECT_DIR}/artifacts/fusion_reranker_19_full.joblib}"
SUBMISSION_OUT="${SUBMISSION_OUT_19:-${PROJECT_DIR}/output/fusion_reranker_19_submission.csv}"
LOG_DIR="${PROJECT_DIR}/logs"
PYTHON="${VENV_DIR}/bin/python"

case "${MODE}" in
    validate|train-full|predict) ;;
    *)
        echo "Usage: bash scripts/train_fusion_reranker_19.sh {validate|train-full|predict}" >&2
        exit 2
        ;;
esac
for required in \
    "${CODE_FILE}" \
    "${DATA_DIR}/train.jsonl" \
    "${DATA_DIR}/train_labels.csv" \
    "${HEAD_DIR}/head.safetensors" \
    "${HEAD_DIR}/cached_head_config.json"; do
    if [[ ! -s "${required}" ]]; then
        echo "Required file is missing or empty: ${required}" >&2
        exit 1
    fi
done
if [[ ! -x "${PYTHON}" ]]; then
    echo "Missing Python environment: ${VENV_DIR}" >&2
    exit 1
fi
if [[ "${MODE}" == "validate" || "${MODE}" == "train-full" ]]; then
    for required in "${CACHE_PATH}" "${CACHE_PATH%.safetensors}.json"; do
        if [[ ! -s "${required}" ]]; then
            echo "Required cache artifact is missing: ${required}" >&2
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
        "${MODEL_OUT}" \
        "${BASE_MODEL_DIR}/model.safetensors" \
        "${BASE_MODEL_DIR}/multimodal_config.json" \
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
if [[ "${ALLOW_UNAPPROVED_19:-0}" == "1" ]]; then
    EXTRA_ARGS+=(--allow-unapproved)
fi
if [[ "${CORRECTION_WEIGHT_19:-auto}" != "auto" ]]; then
    EXTRA_ARGS+=(--correction-weight "${CORRECTION_WEIGHT_19}")
fi

mkdir -p "${LOG_DIR}" "$(dirname -- "${VALIDATION_OUT}")" "$(dirname -- "${MODEL_OUT}")"
LOG_FILE="${LOG_DIR}/fusion_reranker_19_${MODE}_$(date +%Y%m%d_%H%M%S).log"
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=true
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "model=19 mode=${MODE} transformer_training=none pair_mlp_device=cuda"
echo "cache=${CACHE_PATH} head=${HEAD_DIR} base=${BASE_MODEL_DIR}"
echo "validation=${VALIDATION_OUT} output=${MODEL_OUT}"
echo "folds=${FOLDS_19:-5} epochs=${EPOCHS_19:-8} hidden=${HIDDEN_DIM_19:-48}"
echo "log=${LOG_FILE}"

PYTHONHASHSEED="${SEED_19:-42}" PYTHONUNBUFFERED=1 "${PYTHON}" "${CODE_FILE}" "${MODE}" \
    --data-dir "${DATA_DIR}" \
    --cache-path "${CACHE_PATH}" \
    --head-dir "${HEAD_DIR}" \
    --base-model-dir "${BASE_MODEL_DIR}" \
    --validation-out "${VALIDATION_OUT}" \
    --model-out "${MODEL_OUT}" \
    --submission-out "${SUBMISSION_OUT}" \
    --folds "${FOLDS_19:-5}" \
    --required-positive-folds "${REQUIRED_POSITIVE_FOLDS_19:-4}" \
    --hidden-dim "${HIDDEN_DIM_19:-48}" \
    --probability-hidden-dim "${PROBABILITY_HIDDEN_DIM_19:-16}" \
    --dropout "${DROPOUT_19:-0.15}" \
    --epochs "${EPOCHS_19:-8}" \
    --batch-size "${BATCH_SIZE_19:-1024}" \
    --transformer-batch-size "${TRANSFORMER_BATCH_SIZE_19:-8}" \
    --pair-batch-size "${PAIR_BATCH_SIZE_19:-4096}" \
    --head-batch-size "${HEAD_BATCH_SIZE_19:-4096}" \
    --learning-rate "${LEARNING_RATE_19:-1e-3}" \
    --weight-decay "${WEIGHT_DECAY_19:-1e-3}" \
    --max-grad-norm "${MAX_GRAD_NORM_19:-1.0}" \
    --min-route-support "${MIN_ROUTE_SUPPORT_19:-500}" \
    --min-overrides "${MIN_OVERRIDES_19:-50}" \
    --min-net-gain "${MIN_NET_GAIN_19:-5}" \
    --min-pair-oof-gain "${MIN_PAIR_OOF_GAIN_19:-0.0002}" \
    --min-oof-gain "${MIN_OOF_GAIN_19:-0.005}" \
    --alpha-grid "${ALPHA_GRID_19:-0.5,1.0,1.5}" \
    --expert-margin-grid "${EXPERT_MARGIN_GRID_19:-0.05,0.10,0.20}" \
    --base-margin-grid "${BASE_MARGIN_GRID_19:-0.05,0.10,0.20,0.40}" \
    --protected-actions "${PROTECTED_ACTIONS_19:-edit_file,write_file,respond_only}" \
    --seed "${SEED_19:-42}" \
    "${EXTRA_ARGS[@]}" 2>&1 | tee "${LOG_FILE}"

echo "Completed: model=19, mode=${MODE}"
