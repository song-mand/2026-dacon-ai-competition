#!/usr/bin/env bash
set -Eeuo pipefail

# Package an approved experiment-19 model as a fully offline ZIP.

PROJECT_DIR="${PROJECT_DIR:-/home/soohyun/2026 ai 경진대회}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv_mdeberta_py311}"
BASE_MODEL_DIR="${BASE_MODEL_DIR_19:-${PROJECT_DIR}/artifacts/mdeberta_08_recency}"
HEAD_DIR="${HEAD_DIR_19:-${PROJECT_DIR}/artifacts/mdeberta_11_cached_reuse}"
RERANKER_PATH="${MODEL_OUT_19:-${PROJECT_DIR}/artifacts/fusion_reranker_19_full.joblib}"
TRANSFORMER_BATCH_SIZE="${TRANSFORMER_BATCH_SIZE_19:-8}"
PAIR_BATCH_SIZE="${PAIR_BATCH_SIZE_19:-4096}"
CORRECTION_WEIGHT="${CORRECTION_WEIGHT_19:-auto}"
ALLOW_UNAPPROVED="${ALLOW_UNAPPROVED_19:-0}"
SMOKE_TEST="${SMOKE_TEST:-1}"
ZIP_LIMIT_BYTES="${ZIP_LIMIT_BYTES_19:-1000000000}"
ZIP_PATH="${ZIP_PATH:-${PROJECT_DIR}/fusion_reranker_19_$(date +%Y%m%d_%H%M%S).zip}"
PYTHON="${VENV_DIR}/bin/python"

for required in \
    "${PROJECT_DIR}/src/fusion_reranker_19_submission_runner.py" \
    "${PROJECT_DIR}/src/fusion_reranker_19.py" \
    "${PROJECT_DIR}/src/mdeberta_11_cached_reuse.py" \
    "${PROJECT_DIR}/src/mdeberta_06_multimodal.py" \
    "${PROJECT_DIR}/requirements_mdeberta.txt" \
    "${BASE_MODEL_DIR}/model.safetensors" \
    "${BASE_MODEL_DIR}/multimodal_config.json" \
    "${HEAD_DIR}/head.safetensors" \
    "${HEAD_DIR}/cached_head_config.json" \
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
"${PYTHON}" - "${RERANKER_PATH}" "${CORRECTION_WEIGHT}" "${ALLOW_UNAPPROVED}" <<'PY'
import joblib, sys
artifact = joblib.load(sys.argv[1])
allow_unapproved = sys.argv[3] == "1"
if not artifact.get("approved", False) and not allow_unapproved:
    raise SystemExit("Experiment 19 quality gate did not pass")
if not artifact.get("trained_on_full", False):
    raise SystemExit("Experiment 19 was not trained on all rows")
requested = None if sys.argv[2] == "auto" else float(sys.argv[2])
validated = artifact.get("settings", {}).get("correction_weight_override")
if requested != validated:
    raise SystemExit(f"Correction weight changed: {validated} -> {requested}")
status = "PASS" if artifact.get("approved", False) else "WAIVED_BY_USER"
print(f"reranker_gate={status}", "pairs=", len(artifact.get("pair_gates", {})))
PY

STAGE_DIR="$(mktemp -d "${PROJECT_DIR}/.fusion19.XXXXXX")"
cleanup() {
    if [[ -n "${STAGE_DIR:-}" && "${STAGE_DIR}" == "${PROJECT_DIR}"/.fusion19.* ]]; then
        rm -rf -- "${STAGE_DIR}"
    fi
}
trap cleanup EXIT
mkdir -p "${STAGE_DIR}/model"
cp -- "${PROJECT_DIR}/src/fusion_reranker_19_submission_runner.py" "${STAGE_DIR}/script.py"
cp -- "${PROJECT_DIR}/src/fusion_reranker_19.py" "${STAGE_DIR}/fusion_reranker_19.py"
cp -- "${PROJECT_DIR}/src/mdeberta_11_cached_reuse.py" "${STAGE_DIR}/mdeberta_11_cached_reuse.py"
cp -- "${PROJECT_DIR}/src/mdeberta_06_multimodal.py" "${STAGE_DIR}/mdeberta_06_multimodal.py"
cp -- "${PROJECT_DIR}/requirements_mdeberta.txt" "${STAGE_DIR}/requirements.txt"
cp -a -- "${BASE_MODEL_DIR}" "${STAGE_DIR}/model/base"
cp -a -- "${HEAD_DIR}" "${STAGE_DIR}/model/head"
cp -- "${RERANKER_PATH}" "${STAGE_DIR}/model/reranker.joblib"

"${PYTHON}" - "${STAGE_DIR}/model/inference_config.json" \
    "${TRANSFORMER_BATCH_SIZE}" "${PAIR_BATCH_SIZE}" "${CORRECTION_WEIGHT}" \
    "${ALLOW_UNAPPROVED}" <<'PY'
import json, pathlib, sys
correction = None if sys.argv[4] == "auto" else float(sys.argv[4])
pathlib.Path(sys.argv[1]).write_text(json.dumps({
    "transformer_batch_size": int(sys.argv[2]),
    "pair_batch_size": int(sys.argv[3]),
    "correction_weight": correction,
    "allow_unapproved": sys.argv[5] == "1",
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
echo "Created offline experiment-19 ZIP: ${ZIP_PATH}"
du -h "${ZIP_PATH}"
echo "zip_bytes=${ZIP_BYTES} limit_bytes=${ZIP_LIMIT_BYTES}"
