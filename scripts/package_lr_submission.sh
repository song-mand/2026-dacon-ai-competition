#!/usr/bin/env bash
set -Eeuo pipefail

# Package experiment 05 into the competition code-submission ZIP.
# Usage: bash scripts/package_lr_submission.sh

PROJECT_DIR="${PROJECT_DIR:-/home/soohyun/2026 ai 경진대회}"
CODE_DIR="${CODE_DIR:-${PROJECT_DIR}/src}"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv}"
SMOKE_TEST="${SMOKE_TEST:-1}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
ZIP_PATH="${ZIP_PATH:-${PROJECT_DIR}/lr_05_submit_${TIMESTAMP}.zip}"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
    echo "Virtual environment not found: ${VENV_DIR}" >&2
    echo "Run: bash scripts/train_lr.sh train-full" >&2
    exit 1
fi
if [[ -e "${ZIP_PATH}" ]]; then
    echo "Refusing to overwrite existing ZIP: ${ZIP_PATH}" >&2
    exit 1
fi

PYTHON="${VENV_DIR}/bin/python"
MODEL_SOURCE="${PROJECT_DIR}/artifacts/lr_05_context_tfidf.joblib"
REQUIREMENTS_SOURCE="${PROJECT_DIR}/requirements_rf.txt"
RUNNER_SOURCE="${CODE_DIR}/rf_submission_runner.py"
LR_MODULE_SOURCE="${CODE_DIR}/lr_05_context_tfidf.py"
CONTEXT_MODULE_SOURCE="${CODE_DIR}/rf_04_context_meta.py"

if [[ ! -s "${REQUIREMENTS_SOURCE}" ]]; then
    REQUIREMENTS_SOURCE="${SCRIPT_DIR}/../requirements_rf.txt"
fi
for source_file in \
    "${MODEL_SOURCE}" \
    "${REQUIREMENTS_SOURCE}" \
    "${RUNNER_SOURCE}" \
    "${LR_MODULE_SOURCE}" \
    "${CONTEXT_MODULE_SOURCE}"; do
    if [[ ! -s "${source_file}" ]]; then
        echo "Required file is missing or empty: ${source_file}" >&2
        exit 1
    fi
done

STAGE_DIR="$(mktemp -d "${PROJECT_DIR}/.lr_05_submission.XXXXXX")"
cleanup() {
    if [[ -n "${STAGE_DIR:-}" && "${STAGE_DIR}" == "${PROJECT_DIR}"/.lr_05_submission.* ]]; then
        rm -rf -- "${STAGE_DIR}"
    fi
}
trap cleanup EXIT

mkdir -p "${STAGE_DIR}/model"
cp -- "${RUNNER_SOURCE}" "${STAGE_DIR}/script.py"
cp -- "${REQUIREMENTS_SOURCE}" "${STAGE_DIR}/requirements.txt"
cp -- "${MODEL_SOURCE}" "${STAGE_DIR}/model/model.joblib"
cp -- "${LR_MODULE_SOURCE}" "${STAGE_DIR}/lr_05_context_tfidf.py"
cp -- "${CONTEXT_MODULE_SOURCE}" "${STAGE_DIR}/rf_04_context_meta.py"

if [[ "${SMOKE_TEST}" == "1" ]]; then
    for required_file in test.jsonl sample_submission.csv; do
        if [[ ! -s "${DATA_DIR}/${required_file}" ]]; then
            echo "Smoke-test data is missing or empty: ${DATA_DIR}/${required_file}" >&2
            exit 1
        fi
    done
    mkdir -p "${STAGE_DIR}/data"
    cp -- "${DATA_DIR}/test.jsonl" "${STAGE_DIR}/data/test.jsonl"
    cp -- "${DATA_DIR}/sample_submission.csv" "${STAGE_DIR}/data/sample_submission.csv"
    echo "Running five-row local submission smoke test..."
    (cd -- "${STAGE_DIR}" && "${PYTHON}" script.py)
    if [[ ! -s "${STAGE_DIR}/output/submission.csv" ]]; then
        echo "Smoke test did not create output/submission.csv" >&2
        exit 1
    fi
    rm -rf -- "${STAGE_DIR}/data" "${STAGE_DIR}/output"
fi

PACKAGE_FILES=(
    script.py
    requirements.txt
    model/model.joblib
    lr_05_context_tfidf.py
    rf_04_context_meta.py
)
mkdir -p "$(dirname -- "${ZIP_PATH}")"
(cd -- "${STAGE_DIR}" && "${PYTHON}" -c '
import sys
import zipfile

zip_path, *relative_paths = sys.argv[1:]
with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
    for relative_path in relative_paths:
        archive.write(relative_path, arcname=relative_path)
' "${ZIP_PATH}" "${PACKAGE_FILES[@]}")

echo "Created submission ZIP: ${ZIP_PATH}"
du -h "${ZIP_PATH}"
echo "ZIP contents:"
"${PYTHON}" -m zipfile -l "${ZIP_PATH}"
