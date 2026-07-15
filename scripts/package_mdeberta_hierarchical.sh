#!/usr/bin/env bash
set -Eeuo pipefail

# Package experiment 09 as a fully offline Transformer + LR ensemble.

PROJECT_DIR="${PROJECT_DIR:-/home/soohyun/2026 ai 경진대회}"
CODE_DIR="${CODE_DIR:-${PROJECT_DIR}/src}"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv_mdeberta_py311}"
TRANSFORMER_MODEL_DIR="${TRANSFORMER_MODEL_DIR_09:-${PROJECT_DIR}/artifacts/mdeberta_09_hierarchical}"
LR_MODEL_PATH="${LR_MODEL_PATH_09:-${PROJECT_DIR}/artifacts/lr_05_context_tfidf.joblib}"
TRANSFORMER_WEIGHT="${TRANSFORMER_WEIGHT_09:-0.9}"
TRANSFORMER_BATCH_SIZE="${TRANSFORMER_BATCH_SIZE_09:-4}"
SMOKE_TEST="${SMOKE_TEST:-1}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
ZIP_PATH="${ZIP_PATH:-${PROJECT_DIR}/mdeberta_09_hierarchical_${TIMESTAMP}.zip}"

RUNNER_SOURCE="${CODE_DIR}/mdeberta_09_submission_runner.py"
MODEL_MODULE="${CODE_DIR}/mdeberta_09_hierarchical_transition.py"
CORE_MODULE="${CODE_DIR}/mdeberta_06_multimodal.py"
LR_MODULE="${CODE_DIR}/lr_05_context_tfidf.py"
CONTEXT_MODULE="${CODE_DIR}/rf_04_context_meta.py"
REQUIREMENTS_SOURCE="${PROJECT_DIR}/requirements_mdeberta.txt"
PYTHON="${VENV_DIR}/bin/python"

for source_file in \
    "${RUNNER_SOURCE}" \
    "${MODEL_MODULE}" \
    "${CORE_MODULE}" \
    "${LR_MODULE}" \
    "${CONTEXT_MODULE}" \
    "${REQUIREMENTS_SOURCE}" \
    "${LR_MODEL_PATH}" \
    "${TRANSFORMER_MODEL_DIR}/model.safetensors" \
    "${TRANSFORMER_MODEL_DIR}/hierarchical_config.json"; do
    if [[ ! -s "${source_file}" ]]; then
        echo "Required file is missing or empty: ${source_file}" >&2
        exit 1
    fi
done
if [[ ! -x "${PYTHON}" ]]; then
    echo "Missing Transformer virtual environment: ${VENV_DIR}" >&2
    exit 1
fi
if [[ -e "${ZIP_PATH}" ]]; then
    echo "Refusing to overwrite existing ZIP: ${ZIP_PATH}" >&2
    exit 1
fi

STAGE_DIR="$(mktemp -d "${PROJECT_DIR}/.mdeberta09.XXXXXX")"
cleanup() {
    if [[ -n "${STAGE_DIR:-}" && "${STAGE_DIR}" == "${PROJECT_DIR}"/.mdeberta09.* ]]; then
        rm -rf -- "${STAGE_DIR}"
    fi
}
trap cleanup EXIT

mkdir -p "${STAGE_DIR}/model"
cp -- "${RUNNER_SOURCE}" "${STAGE_DIR}/script.py"
cp -- "${MODEL_MODULE}" "${STAGE_DIR}/mdeberta_09_hierarchical_transition.py"
cp -- "${CORE_MODULE}" "${STAGE_DIR}/mdeberta_06_multimodal.py"
cp -- "${LR_MODULE}" "${STAGE_DIR}/lr_05_context_tfidf.py"
cp -- "${CONTEXT_MODULE}" "${STAGE_DIR}/rf_04_context_meta.py"
cp -- "${REQUIREMENTS_SOURCE}" "${STAGE_DIR}/requirements.txt"
cp -a -- "${TRANSFORMER_MODEL_DIR}" "${STAGE_DIR}/model/transformer"
cp -- "${LR_MODEL_PATH}" "${STAGE_DIR}/model/lr.joblib"

"${PYTHON}" -c '
import json, pathlib, sys
weight = float(sys.argv[2])
if not 0.0 <= weight <= 1.0:
    raise SystemExit("TRANSFORMER_WEIGHT_09 must be between 0 and 1")
pathlib.Path(sys.argv[1]).write_text(json.dumps({
    "transformer_weight": weight,
    "transformer_batch_size": int(sys.argv[3]),
    "metric": "macro_f1",
}, indent=2), encoding="utf-8")
' "${STAGE_DIR}/model/ensemble_config.json" "${TRANSFORMER_WEIGHT}" "${TRANSFORMER_BATCH_SIZE}"

if [[ "${SMOKE_TEST}" == "1" ]]; then
    mkdir -p "${STAGE_DIR}/data"
    cp -- "${DATA_DIR}/test.jsonl" "${STAGE_DIR}/data/test.jsonl"
    cp -- "${DATA_DIR}/sample_submission.csv" "${STAGE_DIR}/data/sample_submission.csv"
    echo "Running fully offline experiment-09 smoke inference..."
    (cd -- "${STAGE_DIR}" && TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 "${PYTHON}" script.py)
    if [[ ! -s "${STAGE_DIR}/output/submission.csv" ]]; then
        echo "Offline experiment-09 smoke test failed" >&2
        exit 1
    fi
    rm -rf -- "${STAGE_DIR}/data" "${STAGE_DIR}/output"
fi

mkdir -p "$(dirname -- "${ZIP_PATH}")"
(cd -- "${STAGE_DIR}" && "${PYTHON}" -c '
import pathlib, sys, zipfile
zip_path = pathlib.Path(sys.argv[1])
with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
    for path in sorted(pathlib.Path(".").rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts:
            archive.write(path, arcname=path.as_posix())
' "${ZIP_PATH}")

echo "Created offline experiment-09 ZIP: ${ZIP_PATH}"
du -h "${ZIP_PATH}"
