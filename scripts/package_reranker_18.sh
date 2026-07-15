#!/usr/bin/env bash
set -Eeuo pipefail

# Package an approved experiment-18 artifact as a fully offline ZIP.

PROJECT_DIR="${PROJECT_DIR:-/home/soohyun/2026 ai 경진대회}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv_mdeberta_py311}"
BASE_MODEL_DIR="${BASE_MODEL_DIR_18:-${PROJECT_DIR}/artifacts/mdeberta_08_recency}"
HEAD_DIR="${HEAD_DIR_18:-${PROJECT_DIR}/artifacts/mdeberta_11_cached_reuse}"
LR_MODEL_PATH="${LR_MODEL_PATH_18:-${PROJECT_DIR}/artifacts/lr_05_context_tfidf.joblib}"
RERANKER_PATH="${MODEL_OUT_18:-${PROJECT_DIR}/artifacts/reranker_18_full.joblib}"
BATCH_SIZE="${INFERENCE_BATCH_SIZE_18:-8}"
CORRECTION_WEIGHT="${CORRECTION_WEIGHT_18:-auto}"
SMOKE_TEST="${SMOKE_TEST:-1}"
ZIP_LIMIT_BYTES="${ZIP_LIMIT_BYTES_18:-1000000000}"
ZIP_PATH="${ZIP_PATH:-${PROJECT_DIR}/reranker_18_$(date +%Y%m%d_%H%M%S).zip}"
PYTHON="${VENV_DIR}/bin/python"

for required in \
    "${PROJECT_DIR}/src/reranker_18_submission_runner.py" \
    "${PROJECT_DIR}/src/reranker_18_conditional.py" \
    "${PROJECT_DIR}/src/mdeberta_11_cached_reuse.py" \
    "${PROJECT_DIR}/src/mdeberta_06_multimodal.py" \
    "${PROJECT_DIR}/src/lr_05_context_tfidf.py" \
    "${PROJECT_DIR}/src/rf_04_context_meta.py" \
    "${PROJECT_DIR}/requirements_mdeberta.txt" \
    "${BASE_MODEL_DIR}/model.safetensors" \
    "${BASE_MODEL_DIR}/multimodal_config.json" \
    "${HEAD_DIR}/head.safetensors" \
    "${HEAD_DIR}/cached_head_config.json" \
    "${LR_MODEL_PATH}" \
    "${RERANKER_PATH}"; do
    if [[ ! -s "${required}" ]]; then
        echo "Required file is missing or empty: ${required}" >&2
        exit 1
    fi
done
if [[ ! -x "${PYTHON}" ]]; then
    echo "Missing Python environment: ${VENV_DIR}" >&2
    exit 1
fi
if [[ -e "${ZIP_PATH}" ]]; then
    echo "Refusing to overwrite: ${ZIP_PATH}" >&2
    exit 1
fi
"${PYTHON}" - "${RERANKER_PATH}" "${CORRECTION_WEIGHT}" <<'PY'
import joblib, sys
artifact = joblib.load(sys.argv[1])
if not artifact.get("approved", False):
    raise SystemExit("Reranker quality gate did not pass")
if not artifact.get("trained_on_full", False):
    raise SystemExit("Reranker has not been refitted on the full data")
requested = None if sys.argv[2] == "auto" else float(sys.argv[2])
validated = artifact.get("settings", {}).get("correction_weight_override")
if requested != validated:
    raise SystemExit(
        f"Correction weight changed after validation: {validated} -> {requested}"
    )
print("reranker_gate=PASS", "pairs=", len(artifact.get("pair_gates", {})))
PY

STAGE_DIR="$(mktemp -d "${PROJECT_DIR}/.reranker18.XXXXXX")"
cleanup() {
    if [[ -n "${STAGE_DIR:-}" && "${STAGE_DIR}" == "${PROJECT_DIR}"/.reranker18.* ]]; then
        rm -rf -- "${STAGE_DIR}"
    fi
}
trap cleanup EXIT
mkdir -p "${STAGE_DIR}/model"
cp -- "${PROJECT_DIR}/src/reranker_18_submission_runner.py" "${STAGE_DIR}/script.py"
cp -- "${PROJECT_DIR}/src/reranker_18_conditional.py" "${STAGE_DIR}/reranker_18_conditional.py"
cp -- "${PROJECT_DIR}/src/mdeberta_11_cached_reuse.py" "${STAGE_DIR}/mdeberta_11_cached_reuse.py"
cp -- "${PROJECT_DIR}/src/mdeberta_06_multimodal.py" "${STAGE_DIR}/mdeberta_06_multimodal.py"
cp -- "${PROJECT_DIR}/src/lr_05_context_tfidf.py" "${STAGE_DIR}/lr_05_context_tfidf.py"
cp -- "${PROJECT_DIR}/src/rf_04_context_meta.py" "${STAGE_DIR}/rf_04_context_meta.py"
cp -- "${PROJECT_DIR}/requirements_mdeberta.txt" "${STAGE_DIR}/requirements.txt"
cp -a -- "${BASE_MODEL_DIR}" "${STAGE_DIR}/model/base"
cp -a -- "${HEAD_DIR}" "${STAGE_DIR}/model/head"
cp -- "${LR_MODEL_PATH}" "${STAGE_DIR}/model/lr.joblib"
cp -- "${RERANKER_PATH}" "${STAGE_DIR}/model/reranker.joblib"

"${PYTHON}" - "${STAGE_DIR}/model/inference_config.json" "${BATCH_SIZE}" "${CORRECTION_WEIGHT}" <<'PY'
import json, pathlib, sys
correction = None if sys.argv[3] == "auto" else float(sys.argv[3])
if correction is not None and correction < 0:
    raise SystemExit("CORRECTION_WEIGHT_18 must be auto or non-negative")
pathlib.Path(sys.argv[1]).write_text(json.dumps({
    "batch_size": int(sys.argv[2]),
    "correction_weight": correction,
}, indent=2), encoding="utf-8")
PY

if [[ "${SMOKE_TEST}" == "1" ]]; then
    mkdir -p "${STAGE_DIR}/data"
    cp -- "${PROJECT_DIR}/data/test.jsonl" "${STAGE_DIR}/data/test.jsonl"
    cp -- "${PROJECT_DIR}/data/sample_submission.csv" "${STAGE_DIR}/data/sample_submission.csv"
    (cd -- "${STAGE_DIR}" && TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 "${PYTHON}" script.py)
    test -s "${STAGE_DIR}/output/submission.csv"
    rm -rf -- "${STAGE_DIR}/data" "${STAGE_DIR}/output"
fi

mkdir -p "$(dirname -- "${ZIP_PATH}")"
(cd -- "${STAGE_DIR}" && "${PYTHON}" - "${ZIP_PATH}" <<'PY'
import pathlib, sys, zipfile
target = pathlib.Path(sys.argv[1])
with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
    for path in sorted(pathlib.Path(".").rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts:
            archive.write(path, path.as_posix())
PY
)
ZIP_BYTES="$(stat -c %s "${ZIP_PATH}")"
if (( ZIP_BYTES >= ZIP_LIMIT_BYTES )); then
    echo "ZIP exceeds byte limit: ${ZIP_BYTES} >= ${ZIP_LIMIT_BYTES}" >&2
    rm -f -- "${ZIP_PATH}"
    exit 1
fi
echo "Created offline experiment-18 ZIP: ${ZIP_PATH}"
du -h "${ZIP_PATH}"
echo "zip_bytes=${ZIP_BYTES} limit_bytes=${ZIP_LIMIT_BYTES}"
