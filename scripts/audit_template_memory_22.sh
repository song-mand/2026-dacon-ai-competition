#!/usr/bin/env bash
set -Eeuo pipefail

# Experiment 22 phase A: session-disjoint template-memory quality audit.
# This intentionally creates no submission model when the quality gate fails.

PROJECT_DIR="${PROJECT_DIR:-/home/soohyun/2026 ai 경진대회}"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv_mdeberta_py311}"
CODE_FILE="${PROJECT_DIR}/analysis/audit_template_memory_22.py"
OUTPUT_FILE="${OUTPUT_FILE_22:-${PROJECT_DIR}/analysis/template_memory_22_audit.json}"
LOG_DIR="${PROJECT_DIR}/logs"
PYTHON="${VENV_DIR}/bin/python"

for required in \
    "${CODE_FILE}" \
    "${DATA_DIR}/train.jsonl" \
    "${DATA_DIR}/train_labels.csv"; do
    if [[ ! -s "${required}" ]]; then
        echo "Required file is missing or empty: ${required}" >&2
        exit 1
    fi
done
if [[ ! -x "${PYTHON}" ]]; then
    echo "Missing Python environment: ${VENV_DIR}" >&2
    exit 1
fi

EXTRA_ARGS=()
if [[ -n "${LIMIT:-}" ]]; then
    EXTRA_ARGS+=(--limit "${LIMIT}")
fi

mkdir -p "$(dirname -- "${OUTPUT_FILE}")" "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/template_memory_22_audit_$(date +%Y%m%d_%H%M%S).log"

echo "experiment=22 phase=template-memory-audit"
echo "data=${DATA_DIR} output=${OUTPUT_FILE}"
echo "excluded=${EXCLUDED_ACTIONS_22:-edit_file,write_file,respond_only} log=${LOG_FILE}"

PYTHONHASHSEED="${SEED_22:-42}" PYTHONUNBUFFERED=1 "${PYTHON}" "${CODE_FILE}" \
    --data-dir "${DATA_DIR}" \
    --output "${OUTPUT_FILE}" \
    --folds "${FOLDS_22:-5}" \
    --seed "${SEED_22:-42}" \
    --edge-tokens "${EDGE_TOKENS_22:-12}" \
    --excluded-actions "${EXCLUDED_ACTIONS_22:-edit_file,write_file,respond_only}" \
    "${EXTRA_ARGS[@]}" 2>&1 | tee "${LOG_FILE}"

echo "Completed: experiment=22, phase=template-memory-audit"
