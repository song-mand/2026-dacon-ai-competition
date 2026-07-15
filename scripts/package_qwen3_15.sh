#!/usr/bin/env bash
set -Eeuo pipefail

# Package Qwen3 experiment 15 below the 1,000,000,000-byte limit.

PROJECT_DIR="${PROJECT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv_mdeberta_py311}"
PYTHON="${VENV_DIR}/bin/python"
CODE_DIR="${PROJECT_DIR}/src"
BASE_DIR="${QWEN3_BASE_DIR_15:-${PROJECT_DIR}/artifacts/pretrained/qwen3-embedding-0.6b}"
CLASSIFIER_DIR="${FULL_DIR_15:-${PROJECT_DIR}/artifacts/qwen3_15_full}"
SMOKE_TEST="${SMOKE_TEST:-1}"
ZIP_COMPRESSLEVEL="${ZIP_COMPRESSLEVEL_15:-9}"
MAX_ZIP_BYTES="${MAX_ZIP_BYTES_15:-1000000000}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
ZIP_PATH="${ZIP_PATH:-${PROJECT_DIR}/qwen3_15_${TIMESTAMP}.zip}"

RUNNER="${CODE_DIR}/qwen3_15_submission_runner.py"
MODEL_MODULE="${CODE_DIR}/qwen3_15_lora_prototype.py"
FEATURE_MODULE="${CODE_DIR}/embeddinggemma_14_semantic.py"
WEIGHT_MODULE="${CODE_DIR}/weight_archive_int8.py"
REQUIREMENTS="${PROJECT_DIR}/requirements_qwen3.txt"

for required in \
    "${RUNNER}" \
    "${MODEL_MODULE}" \
    "${FEATURE_MODULE}" \
    "${WEIGHT_MODULE}" \
    "${REQUIREMENTS}" \
    "${BASE_DIR}/model.safetensors" \
    "${BASE_DIR}/config.json" \
    "${CLASSIFIER_DIR}/qwen15_config.json" \
    "${CLASSIFIER_DIR}/head.safetensors" \
    "${CLASSIFIER_DIR}/adapter/adapter_model.safetensors"; do
    if [[ ! -s "${required}" ]]; then
        echo "Required file is missing or empty: ${required}" >&2
        exit 1
    fi
done
if [[ ! -x "${PYTHON}" ]]; then
    echo "Missing environment: ${VENV_DIR}" >&2
    exit 1
fi
if [[ -e "${ZIP_PATH}" ]]; then
    echo "Refusing to overwrite existing ZIP: ${ZIP_PATH}" >&2
    exit 1
fi
"${PYTHON}" - "${CLASSIFIER_DIR}/qwen15_config.json" <<'PY'
import json, pathlib, sys
config = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
if not config.get("trained_on_full", False):
    raise SystemExit("Classifier is validation-only. Run train_qwen3_15.sh train-full first.")
PY

STAGE_DIR="$(mktemp -d "${PROJECT_DIR}/.qwen15.XXXXXX")"
cleanup() {
    if [[ -n "${STAGE_DIR:-}" && "${STAGE_DIR}" == "${PROJECT_DIR}"/.qwen15.* ]]; then
        rm -rf -- "${STAGE_DIR}"
    fi
}
trap cleanup EXIT

mkdir -p "${STAGE_DIR}/model"
cp -- "${RUNNER}" "${STAGE_DIR}/script.py"
cp -- "${MODEL_MODULE}" "${STAGE_DIR}/qwen3_15_lora_prototype.py"
cp -- "${FEATURE_MODULE}" "${STAGE_DIR}/embeddinggemma_14_semantic.py"
cp -- "${WEIGHT_MODULE}" "${STAGE_DIR}/weight_archive_int8.py"
cp -- "${REQUIREMENTS}" "${STAGE_DIR}/requirements.txt"
cp -a -- "${BASE_DIR}" "${STAGE_DIR}/model/base"
cp -a -- "${CLASSIFIER_DIR}" "${STAGE_DIR}/model/classifier"

# local_dir downloads contain only resumability metadata here; it is not
# needed by offline inference and must not enter the submission archive.
rm -rf -- "${STAGE_DIR}/model/base/.cache"

echo "Compacting Qwen3 base checkpoint with per-row INT8 transport format..."
"${PYTHON}" "${WEIGHT_MODULE}" \
    "${STAGE_DIR}/model/base/model.safetensors" \
    "${STAGE_DIR}/model/base/model_int8.safetensors"
rm -f -- "${STAGE_DIR}/model/base/model.safetensors"

if [[ "${SMOKE_TEST}" == "1" ]]; then
    mkdir -p "${STAGE_DIR}/data"
    cp -- "${DATA_DIR}/test.jsonl" "${STAGE_DIR}/data/test.jsonl"
    cp -- "${DATA_DIR}/sample_submission.csv" "${STAGE_DIR}/data/sample_submission.csv"
    echo "Running Qwen3 package with network access disabled..."
    (cd -- "${STAGE_DIR}" && \
        TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=true \
        "${PYTHON}" script.py)
    if [[ ! -s "${STAGE_DIR}/output/submission.csv" ]]; then
        echo "Offline Qwen3 smoke test failed" >&2
        exit 1
    fi
    rm -rf -- "${STAGE_DIR}/data" "${STAGE_DIR}/output"
fi

mkdir -p "$(dirname -- "${ZIP_PATH}")"
(cd -- "${STAGE_DIR}" && "${PYTHON}" - "${ZIP_PATH}" "${ZIP_COMPRESSLEVEL}" <<'PY'
import pathlib, sys, zipfile
path = pathlib.Path(sys.argv[1])
level = int(sys.argv[2])
with zipfile.ZipFile(
    path,
    "w",
    compression=zipfile.ZIP_DEFLATED,
    compresslevel=level,
    allowZip64=True,
) as archive:
    for file in sorted(pathlib.Path(".").rglob("*")):
        if file.is_file() and "__pycache__" not in file.parts:
            archive.write(file, arcname=file.as_posix())
PY
)

echo "Created offline Qwen3 experiment-15 ZIP: ${ZIP_PATH}"
du -h "${ZIP_PATH}"
"${PYTHON}" - "${ZIP_PATH}" "${MAX_ZIP_BYTES}" <<'PY'
import pathlib, sys
path = pathlib.Path(sys.argv[1])
limit = int(sys.argv[2])
size = path.stat().st_size
print(f"zip_bytes={size} limit_bytes={limit} remaining_bytes={limit-size}")
if size > limit:
    raise SystemExit("Qwen3 ZIP exceeds the configured submission limit")
PY
