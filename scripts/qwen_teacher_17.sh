#!/usr/bin/env bash
set -Eeuo pipefail

# Usage: bash scripts/qwen_teacher_17.sh {prepare|smoke|run|score}

PROJECT_DIR="${PROJECT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data}"
VENV_DIR="${VENV_DIR_17:-${PROJECT_DIR}/.venv_qwen_teacher17_py311}"
PYTHON="${VENV_DIR}/bin/python"
CODE_FILE="${PROJECT_DIR}/src/local_qwen_teacher_17.py"
BASE_DIR="${QWEN_TEACHER_BASE_DIR_17:-${PROJECT_DIR}/artifacts/pretrained/qwen3-8b-awq}"
RUN_NAME_17="${RUN_NAME_17:-pilot_v1}"
RUN_DIR="${RUN_DIR_17:-${PROJECT_DIR}/artifacts/qwen_teacher_17/${RUN_NAME_17}}"
MODE="${1:-prepare}"
LOG_DIR="${PROJECT_DIR}/logs"

case "${MODE}" in
    prepare|smoke|run|score) ;;
    *)
        echo "Usage: bash scripts/qwen_teacher_17.sh {prepare|smoke|run|score}" >&2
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
    echo "Missing environment: ${VENV_DIR}" >&2
    echo "Run: bash scripts/setup_qwen_teacher_17.sh" >&2
    exit 1
fi
if [[ "${MODE}" == "smoke" || "${MODE}" == "run" ]]; then
    for required in "${BASE_DIR}/config.json" "${BASE_DIR}/model-00001-of-00002.safetensors"; do
        if [[ ! -s "${required}" ]]; then
            echo "Required teacher checkpoint is missing: ${required}" >&2
            exit 1
        fi
    done
fi

EXTRA_ARGS=()
if [[ -n "${LIMIT_17:-}" ]]; then
    EXTRA_ARGS+=(--limit "${LIMIT_17}")
fi
if [[ "${RETRY_ERRORS_17:-0}" == "1" ]]; then
    EXTRA_ARGS+=(--retry-errors)
fi
if [[ "${ALLOW_CPU_17:-0}" == "1" ]]; then
    EXTRA_ARGS+=(--allow-cpu)
fi
if [[ "${FORCE_17:-0}" == "1" ]]; then
    EXTRA_ARGS+=(--force)
fi

mkdir -p "${RUN_DIR}" "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/qwen_teacher_17_${RUN_NAME_17}_${MODE}_$(date +%Y%m%d_%H%M%S).log"

export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=true
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "experiment=17 mode=${MODE} run=${RUN_NAME_17}"
echo "teacher=${BASE_DIR} batch=${BATCH_SIZE_17:-2} max_input=${MAX_INPUT_TOKENS_17:-2048}"
echo "run_dir=${RUN_DIR}"
echo "log=${LOG_FILE}"

PYTHONHASHSEED="${SEED_17:-42}" PYTHONUNBUFFERED=1 "${PYTHON}" "${CODE_FILE}" "${MODE}" \
    --project-dir "${PROJECT_DIR}" \
    --data-dir "${DATA_DIR}" \
    --base-dir "${BASE_DIR}" \
    --run-dir "${RUN_DIR}" \
    --per-class "${PER_CLASS_17:-100}" \
    --valid-size "${VALID_SIZE_17:-0.20}" \
    --recent-events "${RECENT_EVENTS_17:-12}" \
    --batch-size "${BATCH_SIZE_17:-2}" \
    --max-input-tokens "${MAX_INPUT_TOKENS_17:-2048}" \
    --max-new-tokens "${MAX_NEW_TOKENS_17:-16}" \
    --smoke-count "${SMOKE_COUNT_17:-3}" \
    --log-steps "${LOG_STEPS_17:-20}" \
    --gate-macro-f1 "${GATE_MACRO_F1_17:-0.75}" \
    --gate-coverage "${GATE_COVERAGE_17:-0.98}" \
    --seed "${SEED_17:-42}" \
    "${EXTRA_ARGS[@]}" 2>&1 | tee "${LOG_FILE}"

echo "Completed: experiment=17, mode=${MODE}"
