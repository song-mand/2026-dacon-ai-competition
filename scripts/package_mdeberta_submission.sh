#!/usr/bin/env bash
set -Eeuo pipefail

# Create a fully offline experiment-06 competition ZIP.
# Usage: bash scripts/package_mdeberta_submission.sh

PROJECT_DIR="${PROJECT_DIR:-/home/soohyun/2026 ai 경진대회}"
CODE_DIR="${CODE_DIR:-${PROJECT_DIR}/src}"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv_mdeberta_py311}"
MODEL_DIR="${MODEL_DIR_06:-${PROJECT_DIR}/artifacts/mdeberta_06}"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SMOKE_TEST="${SMOKE_TEST:-1}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
ZIP_PATH="${ZIP_PATH:-${PROJECT_DIR}/mdeberta_06_submit_${TIMESTAMP}.zip}"

RUNNER_SOURCE="${CODE_DIR}/mdeberta_submission_runner.py"
MODULE_SOURCE="${CODE_DIR}/mdeberta_06_multimodal.py"
REQUIREMENTS_SOURCE="${PROJECT_DIR}/requirements_mdeberta.txt"
if [[ ! -s "${RUNNER_SOURCE}" ]]; then
    RUNNER_SOURCE="${SCRIPT_DIR}/../src/mdeberta_submission_runner.py"
fi
if [[ ! -s "${MODULE_SOURCE}" ]]; then
    MODULE_SOURCE="${SCRIPT_DIR}/../src/mdeberta_06_multimodal.py"
fi
if [[ ! -s "${REQUIREMENTS_SOURCE}" ]]; then
    REQUIREMENTS_SOURCE="${SCRIPT_DIR}/../requirements_mdeberta.txt"
fi

for source_file in \
    "${RUNNER_SOURCE}" \
    "${MODULE_SOURCE}" \
    "${REQUIREMENTS_SOURCE}" \
    "${MODEL_DIR}/model.safetensors" \
    "${MODEL_DIR}/multimodal_config.json" \
    "${MODEL_DIR}/encoder_config/config.json" \
    "${MODEL_DIR}/tokenizer/tokenizer_config.json"; do
    if [[ ! -s "${source_file}" ]]; then
        echo "Required offline artifact is missing or empty: ${source_file}" >&2
        exit 1
    fi
done
if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
    echo "Transformer virtual environment not found: ${VENV_DIR}" >&2
    exit 1
fi
if [[ -e "${ZIP_PATH}" ]]; then
    echo "Refusing to overwrite existing ZIP: ${ZIP_PATH}" >&2
    exit 1
fi

PYTHON="${VENV_DIR}/bin/python"
STAGE_DIR="$(mktemp -d "${PROJECT_DIR}/.mdeberta_submission.XXXXXX")"
cleanup() {
    if [[ -n "${STAGE_DIR:-}" && "${STAGE_DIR}" == "${PROJECT_DIR}"/.mdeberta_submission.* ]]; then
        rm -rf -- "${STAGE_DIR}"
    fi
}
trap cleanup EXIT

cp -- "${RUNNER_SOURCE}" "${STAGE_DIR}/script.py"
cp -- "${MODULE_SOURCE}" "${STAGE_DIR}/mdeberta_06_multimodal.py"
cp -- "${REQUIREMENTS_SOURCE}" "${STAGE_DIR}/requirements.txt"
cp -a -- "${MODEL_DIR}" "${STAGE_DIR}/model"

if [[ "${SMOKE_TEST}" == "1" ]]; then
    for required_file in test.jsonl sample_submission.csv; do
        if [[ ! -s "${DATA_DIR}/${required_file}" ]]; then
            echo "Missing smoke-test data: ${DATA_DIR}/${required_file}" >&2
            exit 1
        fi
    done
    mkdir -p "${STAGE_DIR}/data"
    cp -- "${DATA_DIR}/test.jsonl" "${STAGE_DIR}/data/test.jsonl"
    cp -- "${DATA_DIR}/sample_submission.csv" "${STAGE_DIR}/data/sample_submission.csv"
    echo "Running fully offline five-row smoke test..."
    (cd -- "${STAGE_DIR}" && \
        TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 "${PYTHON}" script.py)
    if [[ ! -s "${STAGE_DIR}/output/submission.csv" ]]; then
        echo "Offline smoke test did not create output/submission.csv" >&2
        exit 1
    fi
    rm -rf -- "${STAGE_DIR}/data" "${STAGE_DIR}/output"
fi

mkdir -p "$(dirname -- "${ZIP_PATH}")"
(cd -- "${STAGE_DIR}" && "${PYTHON}" -c '
import pathlib
import sys
import zipfile

zip_path = pathlib.Path(sys.argv[1])
root = pathlib.Path(".")
with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
    for path in sorted(root.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts:
            archive.write(path, arcname=path.as_posix())
' "${ZIP_PATH}")

echo "Created fully offline submission ZIP: ${ZIP_PATH}"
du -h "${ZIP_PATH}"
echo "Largest packaged files:"
du -ah "${STAGE_DIR}" | sort -h | tail -10
