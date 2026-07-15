#!/usr/bin/env bash
set -Eeuo pipefail

# Train experiment 05: context TF-IDF + metadata -> Logistic Regression.
#
# Usage:
#   bash scripts/train_lr.sh validate
#   bash scripts/train_lr.sh train-full
#
# Environment overrides:
#   PROJECT_DIR, CODE_DIR, DATA_DIR, VENV_DIR, LIMIT
#   RECENT_EVENTS_05, C_05, MAX_ITER_05, SOLVER_05, CLASS_WEIGHT_05

PROJECT_DIR="${PROJECT_DIR:-/home/soohyun/2026 ai 경진대회}"
CODE_DIR="${CODE_DIR:-${PROJECT_DIR}/src}"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv}"
RUN_MODE="${1:-validate}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CODE_FILE="${CODE_DIR}/lr_05_context_tfidf.py"
REQUIREMENTS_FILE="${PROJECT_DIR}/requirements_rf.txt"
MODEL_OUT="${PROJECT_DIR}/artifacts/lr_05_context_tfidf.joblib"
SUBMISSION_OUT="${PROJECT_DIR}/output/lr_05_submission.csv"
LOG_DIR="${PROJECT_DIR}/logs"

if [[ "${RUN_MODE}" != "validate" && "${RUN_MODE}" != "train-full" ]]; then
    echo "Usage: bash scripts/train_lr.sh {validate|train-full}" >&2
    exit 2
fi
if [[ ! -s "${CODE_FILE}" ]]; then
    CODE_FILE="${SCRIPT_DIR}/../src/lr_05_context_tfidf.py"
fi
if [[ ! -s "${CODE_FILE}" ]]; then
    echo "Training code is missing or empty: lr_05_context_tfidf.py" >&2
    exit 1
fi
if [[ ! -s "${REQUIREMENTS_FILE}" ]]; then
    REQUIREMENTS_FILE="${SCRIPT_DIR}/../requirements_rf.txt"
fi
if [[ ! -s "${REQUIREMENTS_FILE}" ]]; then
    echo "requirements_rf.txt is missing or empty" >&2
    exit 1
fi
for required_file in train.jsonl train_labels.csv; do
    if [[ ! -s "${DATA_DIR}/${required_file}" ]]; then
        echo "Missing or empty data file: ${DATA_DIR}/${required_file}" >&2
        exit 1
    fi
done

mkdir -p "${PROJECT_DIR}/artifacts" "${PROJECT_DIR}/output" "${LOG_DIR}"
if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
    echo "Creating virtual environment: ${VENV_DIR}"
    python3 -m venv "${VENV_DIR}"
fi

PYTHON="${VENV_DIR}/bin/python"
if ! "${PYTHON}" -c "import numpy, scipy, sklearn, joblib" >/dev/null 2>&1; then
    "${PYTHON}" -m pip install --upgrade pip
    "${PYTHON}" -m pip install -r "${REQUIREMENTS_FILE}"
fi

EXTRA_ARGS=()
if [[ -n "${LIMIT:-}" ]]; then
    EXTRA_ARGS+=(--limit "${LIMIT}")
fi

LOG_FILE="${LOG_DIR}/lr_05_${RUN_MODE}_$(date +%Y%m%d_%H%M%S).log"
echo "model=05 mode=${RUN_MODE} code=${CODE_FILE}"
echo "log=${LOG_FILE}"

PYTHONHASHSEED=42 PYTHONUNBUFFERED=1 "${PYTHON}" "${CODE_FILE}" \
    --data-dir "${DATA_DIR}" \
    --mode "${RUN_MODE}" \
    --model-out "${MODEL_OUT}" \
    --submission-out "${SUBMISSION_OUT}" \
    --recent-events "${RECENT_EVENTS_05:-6}" \
    --c "${C_05:-2.0}" \
    --max-iter "${MAX_ITER_05:-500}" \
    --solver "${SOLVER_05:-lbfgs}" \
    --class-weight "${CLASS_WEIGHT_05:-balanced}" \
    --meta-weight "${META_WEIGHT_05:-1.0}" \
    --random-state 42 \
    "${EXTRA_ARGS[@]}" 2>&1 | tee "${LOG_FILE}"

echo "Completed: model=05, mode=${RUN_MODE}"
