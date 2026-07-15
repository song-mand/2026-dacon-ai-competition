#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_DIR="${PROJECT_DIR:-/home/soohyun/2026 ai 경진대회}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv_mdeberta_py311}"
BASE_MODEL_DIR="${BASE_MODEL_DIR_21:-${PROJECT_DIR}/artifacts/mdeberta_08_recency}"
HEAD_DIR="${HEAD_DIR_21:-${PROJECT_DIR}/artifacts/mdeberta_11_cached_reuse}"
MODEL_PATH="${MODEL_OUT_21:-${PROJECT_DIR}/artifacts/attention_residual_21_full.joblib}"
ALLOW_UNAPPROVED="${ALLOW_UNAPPROVED_21:-0}"
SMOKE_TEST="${SMOKE_TEST:-1}"
ZIP_LIMIT_BYTES="${ZIP_LIMIT_BYTES_21:-1000000000}"
ZIP_PATH="${ZIP_PATH:-${PROJECT_DIR}/attention_residual_21_$(date +%Y%m%d_%H%M%S).zip}"
PYTHON="${VENV_DIR}/bin/python"

for required in \
    "${PROJECT_DIR}/src/attention_residual_21_submission_runner.py" \
    "${PROJECT_DIR}/src/attention_residual_21.py" \
    "${PROJECT_DIR}/src/mdeberta_06_multimodal.py" \
    "${PROJECT_DIR}/src/mdeberta_11_cached_reuse.py" \
    "${PROJECT_DIR}/requirements_mdeberta.txt" \
    "${BASE_MODEL_DIR}/model.safetensors" \
    "${BASE_MODEL_DIR}/multimodal_config.json" \
    "${HEAD_DIR}/head.safetensors" \
    "${HEAD_DIR}/cached_head_config.json" \
    "${MODEL_PATH}"; do
    if [[ ! -s "${required}" ]]; then
        echo "Required file is missing or empty: ${required}" >&2
        exit 1
    fi
done
"${PYTHON}" - "${MODEL_PATH}" "${ALLOW_UNAPPROVED}" <<'PY'
import joblib, sys
artifact = joblib.load(sys.argv[1])
if not artifact.get("trained_on_full", False):
    raise SystemExit("Experiment 21 artifact was not promoted")
if not artifact.get("approved", False) and sys.argv[2] != "1":
    raise SystemExit("Experiment 21 quality gate failed")
print("quality_gate=", "PASS" if artifact.get("approved") else "WAIVED_BY_USER")
PY

STAGE_DIR="$(mktemp -d "${PROJECT_DIR}/.attention21.XXXXXX")"
cleanup() {
    if [[ -n "${STAGE_DIR:-}" && "${STAGE_DIR}" == "${PROJECT_DIR}"/.attention21.* ]]; then
        rm -rf -- "${STAGE_DIR}"
    fi
}
trap cleanup EXIT
mkdir -p "${STAGE_DIR}/model"
cp -- "${PROJECT_DIR}/src/attention_residual_21_submission_runner.py" "${STAGE_DIR}/script.py"
cp -- "${PROJECT_DIR}/src/attention_residual_21.py" "${STAGE_DIR}/attention_residual_21.py"
cp -- "${PROJECT_DIR}/src/mdeberta_06_multimodal.py" "${STAGE_DIR}/mdeberta_06_multimodal.py"
cp -- "${PROJECT_DIR}/src/mdeberta_11_cached_reuse.py" "${STAGE_DIR}/mdeberta_11_cached_reuse.py"
cp -- "${PROJECT_DIR}/requirements_mdeberta.txt" "${STAGE_DIR}/requirements.txt"
cp -a -- "${BASE_MODEL_DIR}" "${STAGE_DIR}/model/base"
cp -a -- "${HEAD_DIR}" "${STAGE_DIR}/model/head"
cp -- "${MODEL_PATH}" "${STAGE_DIR}/model/attention_ensemble.joblib"

if [[ "${SMOKE_TEST}" == "1" ]]; then
    mkdir -p "${STAGE_DIR}/data"
    cp -- "${PROJECT_DIR}/data/test.jsonl" "${STAGE_DIR}/data/test.jsonl"
    cp -- "${PROJECT_DIR}/data/sample_submission.csv" "${STAGE_DIR}/data/sample_submission.csv"
    (cd -- "${STAGE_DIR}" && TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 "${PYTHON}" script.py)
    test -s "${STAGE_DIR}/output/submission.csv"
    rm -rf -- "${STAGE_DIR}/data" "${STAGE_DIR}/output"
fi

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
echo "Created offline experiment-21 ZIP: ${ZIP_PATH}"
du -h "${ZIP_PATH}"
echo "zip_bytes=${ZIP_BYTES} limit_bytes=${ZIP_LIMIT_BYTES}"
