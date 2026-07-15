#!/usr/bin/env bash
set -Eeuo pipefail

# Build a fully offline experiment-11 + LR ensemble ZIP.

PROJECT_DIR="${PROJECT_DIR:-/home/soohyun/2026 ai 경진대회}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv_mdeberta_py311}"
BASE_MODEL_DIR="${BASE_MODEL_DIR_11:-${PROJECT_DIR}/artifacts/mdeberta_08_recency}"
HEAD_DIR="${HEAD_DIR_11:-${PROJECT_DIR}/artifacts/mdeberta_11_cached_reuse}"
LR_MODEL_PATH="${LR_MODEL_PATH_11:-${PROJECT_DIR}/artifacts/lr_05_context_tfidf.joblib}"
TRANSFORMER_WEIGHT="${TRANSFORMER_WEIGHT_11:-0.9}"
CORRECTION_WEIGHT="${CORRECTION_WEIGHT_11:-auto}"
BATCH_SIZE="${BATCH_SIZE_11:-8}"
SMOKE_TEST="${SMOKE_TEST:-1}"
ZIP_PATH="${ZIP_PATH:-${PROJECT_DIR}/mdeberta_11_cached_reuse_$(date +%Y%m%d_%H%M%S).zip}"
PYTHON="${VENV_DIR}/bin/python"

for required in \
    "${PROJECT_DIR}/src/mdeberta_11_submission_runner.py" \
    "${PROJECT_DIR}/src/mdeberta_11_cached_reuse.py" \
    "${PROJECT_DIR}/src/mdeberta_06_multimodal.py" \
    "${PROJECT_DIR}/src/lr_05_context_tfidf.py" \
    "${PROJECT_DIR}/src/rf_04_context_meta.py" \
    "${PROJECT_DIR}/requirements_mdeberta.txt" \
    "${BASE_MODEL_DIR}/model.safetensors" \
    "${BASE_MODEL_DIR}/multimodal_config.json" \
    "${HEAD_DIR}/head.safetensors" \
    "${HEAD_DIR}/cached_head_config.json" \
    "${LR_MODEL_PATH}"; do
    if [[ ! -s "${required}" ]]; then
        echo "Required file is missing or empty: ${required}" >&2
        exit 1
    fi
done
if [[ -e "${ZIP_PATH}" ]]; then
    echo "Refusing to overwrite: ${ZIP_PATH}" >&2
    exit 1
fi

STAGE_DIR="$(mktemp -d "${PROJECT_DIR}/.mdeberta11.XXXXXX")"
cleanup() {
    if [[ -n "${STAGE_DIR:-}" && "${STAGE_DIR}" == "${PROJECT_DIR}"/.mdeberta11.* ]]; then
        rm -rf -- "${STAGE_DIR}"
    fi
}
trap cleanup EXIT
mkdir -p "${STAGE_DIR}/model"
cp -- "${PROJECT_DIR}/src/mdeberta_11_submission_runner.py" "${STAGE_DIR}/script.py"
cp -- "${PROJECT_DIR}/src/mdeberta_11_cached_reuse.py" "${STAGE_DIR}/mdeberta_11_cached_reuse.py"
cp -- "${PROJECT_DIR}/src/mdeberta_06_multimodal.py" "${STAGE_DIR}/mdeberta_06_multimodal.py"
cp -- "${PROJECT_DIR}/src/lr_05_context_tfidf.py" "${STAGE_DIR}/lr_05_context_tfidf.py"
cp -- "${PROJECT_DIR}/src/rf_04_context_meta.py" "${STAGE_DIR}/rf_04_context_meta.py"
cp -- "${PROJECT_DIR}/requirements_mdeberta.txt" "${STAGE_DIR}/requirements.txt"
cp -a -- "${BASE_MODEL_DIR}" "${STAGE_DIR}/model/base"
cp -a -- "${HEAD_DIR}" "${STAGE_DIR}/model/head"
cp -- "${LR_MODEL_PATH}" "${STAGE_DIR}/model/lr.joblib"

"${PYTHON}" -c '
import json, pathlib, sys
weight = float(sys.argv[2])
if not 0.0 <= weight <= 1.0:
    raise SystemExit("TRANSFORMER_WEIGHT_11 must be between 0 and 1")
correction = None if sys.argv[4] == "auto" else float(sys.argv[4])
if correction is not None and correction < 0:
    raise SystemExit("CORRECTION_WEIGHT_11 must be auto or a non-negative number")
pathlib.Path(sys.argv[1]).write_text(json.dumps({
    "transformer_weight": weight,
    "batch_size": int(sys.argv[3]),
    "correction_weight": correction,
}, indent=2), encoding="utf-8")
' "${STAGE_DIR}/model/ensemble_config.json" "${TRANSFORMER_WEIGHT}" "${BATCH_SIZE}" "${CORRECTION_WEIGHT}"

if [[ "${SMOKE_TEST}" == "1" ]]; then
    mkdir -p "${STAGE_DIR}/data"
    cp -- "${PROJECT_DIR}/data/test.jsonl" "${STAGE_DIR}/data/test.jsonl"
    cp -- "${PROJECT_DIR}/data/sample_submission.csv" "${STAGE_DIR}/data/sample_submission.csv"
    (cd -- "${STAGE_DIR}" && TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 "${PYTHON}" script.py)
    test -s "${STAGE_DIR}/output/submission.csv"
    rm -rf -- "${STAGE_DIR}/data" "${STAGE_DIR}/output"
fi

mkdir -p "$(dirname -- "${ZIP_PATH}")"
(cd -- "${STAGE_DIR}" && "${PYTHON}" -c '
import pathlib, sys, zipfile
target = pathlib.Path(sys.argv[1])
with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
    for path in sorted(pathlib.Path(".").rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts:
            archive.write(path, path.as_posix())
' "${ZIP_PATH}")
echo "Created offline experiment-11 ZIP: ${ZIP_PATH}"
du -h "${ZIP_PATH}"
