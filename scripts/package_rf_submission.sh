#!/usr/bin/env bash
set -Eeuo pipefail

# Package a trained RF artifact into the competition code-submission ZIP.
#
# Usage:
#   bash scripts/package_rf_submission.sh 03
#   bash scripts/package_rf_submission.sh 04
#
# Environment overrides:
#   PROJECT_DIR, CODE_DIR, DATA_DIR, VENV_DIR, ZIP_PATH, SMOKE_TEST=0

PROJECT_DIR="${PROJECT_DIR:-/home/soohyun/2026 ai 경진대회}"
CODE_DIR="${CODE_DIR:-${PROJECT_DIR}/src}"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv}"
MODEL_KIND="${1:-04}"
SMOKE_TEST="${SMOKE_TEST:-1}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
ZIP_PATH="${ZIP_PATH:-${PROJECT_DIR}/rf_${MODEL_KIND}_submit_${TIMESTAMP}.zip}"

if [[ "${MODEL_KIND}" != "03" && "${MODEL_KIND}" != "04" ]]; then
    echo "Usage: bash scripts/package_rf_submission.sh {03|04}" >&2
    exit 2
fi
if [[ -e "${ZIP_PATH}" ]]; then
    echo "Refusing to overwrite existing ZIP: ${ZIP_PATH}" >&2
    exit 1
fi
if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
    echo "Virtual environment not found: ${VENV_DIR}" >&2
    echo "Run scripts/train_rf.sh first." >&2
    exit 1
fi

PYTHON="${VENV_DIR}/bin/python"

resolve_support_file() {
    local filename="$1"
    if [[ -s "${CODE_DIR}/${filename}" ]]; then
        printf '%s\n' "${CODE_DIR}/${filename}"
    elif [[ -s "${SCRIPT_DIR}/../src/${filename}" ]]; then
        printf '%s\n' "${SCRIPT_DIR}/../src/${filename}"
    else
        echo "Required file not found: ${filename}" >&2
        return 1
    fi
}

RUNNER_SOURCE="$(resolve_support_file rf_submission_runner.py)"
REQUIREMENTS_SOURCE="${PROJECT_DIR}/requirements_rf.txt"
if [[ ! -s "${REQUIREMENTS_SOURCE}" ]]; then
    REQUIREMENTS_SOURCE="${SCRIPT_DIR}/../requirements_rf.txt"
fi
if [[ ! -s "${REQUIREMENTS_SOURCE}" ]]; then
    echo "Required file not found: requirements_rf.txt" >&2
    exit 1
fi

case "${MODEL_KIND}" in
    03)
        MODEL_SOURCE="${PROJECT_DIR}/artifacts/rf_03_text_svd.joblib"
        ;;
    04)
        MODEL_SOURCE="${PROJECT_DIR}/artifacts/rf_04_context_meta.joblib"
        CONTEXT_MODULE_SOURCE="$(resolve_support_file rf_04_context_meta.py)"
        ;;
esac

if [[ ! -s "${MODEL_SOURCE}" ]]; then
    echo "Trained model not found: ${MODEL_SOURCE}" >&2
    echo "Run: bash scripts/train_rf.sh ${MODEL_KIND} train-full" >&2
    exit 1
fi

STAGE_DIR="$(mktemp -d "${PROJECT_DIR}/.rf_submission_${MODEL_KIND}.XXXXXX")"
cleanup() {
    if [[ -n "${STAGE_DIR:-}" && "${STAGE_DIR}" == "${PROJECT_DIR}"/.rf_submission_* ]]; then
        rm -rf -- "${STAGE_DIR}"
    fi
}
trap cleanup EXIT

mkdir -p "${STAGE_DIR}/model"
cp -- "${RUNNER_SOURCE}" "${STAGE_DIR}/script.py"
cp -- "${REQUIREMENTS_SOURCE}" "${STAGE_DIR}/requirements.txt"
cp -- "${MODEL_SOURCE}" "${STAGE_DIR}/model/model.joblib"

PACKAGE_FILES=(script.py requirements.txt model/model.joblib)
if [[ "${MODEL_KIND}" == "04" ]]; then
    cp -- "${CONTEXT_MODULE_SOURCE}" "${STAGE_DIR}/rf_04_context_meta.py"
    PACKAGE_FILES+=(rf_04_context_meta.py)
fi

if [[ "${SMOKE_TEST}" == "1" ]]; then
    for required_file in test.jsonl sample_submission.csv; do
        if [[ ! -f "${DATA_DIR}/${required_file}" ]]; then
            echo "Smoke-test data not found: ${DATA_DIR}/${required_file}" >&2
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
