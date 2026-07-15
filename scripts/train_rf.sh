#!/usr/bin/env bash
set -Eeuo pipefail

# Usage:
#   bash scripts/train_rf.sh 03 validate
#   bash scripts/train_rf.sh 04 validate
#   bash scripts/train_rf.sh 04 train-full
#   bash scripts/train_rf.sh all validate
#
# Environment overrides:
#   PROJECT_DIR, CODE_DIR, DATA_DIR, VENV_DIR, N_JOBS, LIMIT

PROJECT_DIR="${PROJECT_DIR:-/home/soohyun/2026 ai 경진대회}"
CODE_DIR="${CODE_DIR:-${PROJECT_DIR}/src}"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv}"
N_JOBS="${N_JOBS:--1}"

MODEL_KIND="${1:-04}"
RUN_MODE="${2:-validate}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ARTIFACT_DIR="${PROJECT_DIR}/artifacts"
OUTPUT_DIR="${PROJECT_DIR}/output"
LOG_DIR="${PROJECT_DIR}/logs"

usage() {
    echo "Usage: bash scripts/train_rf.sh {03|04|all} {validate|train-full}" >&2
}

if [[ "${MODEL_KIND}" != "03" && "${MODEL_KIND}" != "04" && "${MODEL_KIND}" != "all" ]]; then
    usage
    exit 2
fi
if [[ "${RUN_MODE}" != "validate" && "${RUN_MODE}" != "train-full" ]]; then
    usage
    exit 2
fi

for required_file in train.jsonl train_labels.csv; do
    if [[ ! -s "${DATA_DIR}/${required_file}" ]]; then
        echo "Missing data file: ${DATA_DIR}/${required_file}" >&2
        exit 1
    fi
done

mkdir -p "${ARTIFACT_DIR}" "${OUTPUT_DIR}" "${LOG_DIR}"

if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
    echo "Creating virtual environment: ${VENV_DIR}"
    python3 -m venv "${VENV_DIR}"
fi

PYTHON="${VENV_DIR}/bin/python"

if ! "${PYTHON}" -c "import numpy, scipy, sklearn, joblib" >/dev/null 2>&1; then
    REQUIREMENTS_FILE="${PROJECT_DIR}/requirements_rf.txt"
    if [[ ! -s "${REQUIREMENTS_FILE}" ]]; then
        REQUIREMENTS_FILE="${CODE_DIR}/requirements_rf.txt"
    fi
    if [[ ! -s "${REQUIREMENTS_FILE}" ]]; then
        REQUIREMENTS_FILE="${SCRIPT_DIR}/../requirements_rf.txt"
    fi
    if [[ ! -s "${REQUIREMENTS_FILE}" ]]; then
        echo "requirements_rf.txt was not found in the project root" >&2
        exit 1
    fi
    echo "Installing dependencies from ${REQUIREMENTS_FILE}"
    "${PYTHON}" -m pip install --upgrade pip
    "${PYTHON}" -m pip install -r "${REQUIREMENTS_FILE}"
fi

resolve_code_file() {
    local filename="$1"
    if [[ -s "${CODE_DIR}/${filename}" ]]; then
        printf '%s\n' "${CODE_DIR}/${filename}"
    elif [[ -s "${SCRIPT_DIR}/../src/${filename}" ]]; then
        # Resolve the standard project layout even when PROJECT_DIR is overridden.
        printf '%s\n' "${SCRIPT_DIR}/../src/${filename}"
    else
        echo "Training code is missing or empty: ${CODE_DIR}/${filename}" >&2
        echo "Fallback is also missing or empty: ${SCRIPT_DIR}/../src/${filename}" >&2
        return 1
    fi
}

run_model() {
    local kind="$1"
    local code_file model_out submission_out log_file
    local -a model_args extra_args

    extra_args=()
    if [[ -n "${LIMIT:-}" ]]; then
        extra_args+=(--limit "${LIMIT}")
    fi

    case "${kind}" in
        03)
            code_file="$(resolve_code_file rf_03_text_svd.py)"
            model_out="${ARTIFACT_DIR}/rf_03_text_svd.joblib"
            submission_out="${OUTPUT_DIR}/rf_03_submission.csv"
            model_args=(
                --svd-components "${SVD_COMPONENTS_03:-256}"
                --n-estimators "${N_ESTIMATORS_03:-500}"
                --max-depth "${MAX_DEPTH_03:-35}"
                --min-samples-leaf "${MIN_SAMPLES_LEAF_03:-2}"
            )
            ;;
        04)
            code_file="$(resolve_code_file rf_04_context_meta.py)"
            model_out="${ARTIFACT_DIR}/rf_04_context_meta.joblib"
            submission_out="${OUTPUT_DIR}/rf_04_submission.csv"
            model_args=(
                --recent-events "${RECENT_EVENTS_04:-6}"
                --svd-components "${SVD_COMPONENTS_04:-384}"
                --n-estimators "${N_ESTIMATORS_04:-600}"
                --max-depth "${MAX_DEPTH_04:-40}"
                --min-samples-leaf "${MIN_SAMPLES_LEAF_04:-2}"
            )
            ;;
    esac

    log_file="${LOG_DIR}/rf_${kind}_${RUN_MODE}_$(date +%Y%m%d_%H%M%S).log"
    echo "model=${kind} mode=${RUN_MODE} code=${code_file}"
    echo "log=${log_file}"

    PYTHONHASHSEED=42 PYTHONUNBUFFERED=1 "${PYTHON}" "${code_file}" \
        --data-dir "${DATA_DIR}" \
        --mode "${RUN_MODE}" \
        --model-out "${model_out}" \
        --submission-out "${submission_out}" \
        --random-state 42 \
        --n-jobs "${N_JOBS}" \
        "${extra_args[@]}" \
        "${model_args[@]}" 2>&1 | tee "${log_file}"
}

if [[ "${MODEL_KIND}" == "all" ]]; then
    run_model 03
    run_model 04
else
    run_model "${MODEL_KIND}"
fi

echo "Completed: model=${MODEL_KIND}, mode=${RUN_MODE}"
