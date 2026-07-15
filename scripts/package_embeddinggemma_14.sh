#!/usr/bin/env bash
set -Eeuo pipefail

# Package experiment 14 as a fully offline three-model ensemble.
# Default: EmbeddingGemma 0.20 + mDeBERTa-13 0.70 + LR 0.10.

PROJECT_DIR="${PROJECT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
CODE_DIR="${PROJECT_DIR}/src"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv_mdeberta_py311}"
PYTHON="${VENV_DIR}/bin/python"

ENCODER_DIR="${EMBEDDINGGEMMA_DIR_14:-${PROJECT_DIR}/artifacts/pretrained/embeddinggemma-300m-bf16}"
HEAD_DIR="${OUTPUT_DIR_14:-${PROJECT_DIR}/artifacts/embeddinggemma_14_semantic}"
MDEBERTA_DIR="${MDEBERTA_MODEL_DIR_14:-${PROJECT_DIR}/artifacts/mdeberta_13_partial_top2}"
LR_MODEL="${LR_MODEL_PATH_14:-${PROJECT_DIR}/artifacts/lr_05_context_tfidf.joblib}"

EMBEDDING_WEIGHT="${EMBEDDING_WEIGHT_14:-0.20}"
MDEBERTA_WEIGHT="${MDEBERTA_WEIGHT_14:-0.70}"
LR_WEIGHT="${LR_WEIGHT_14:-0.10}"
EMBEDDING_BATCH_SIZE="${EMBEDDING_BATCH_SIZE_14:-32}"
HEAD_BATCH_SIZE="${HEAD_INFER_BATCH_SIZE_14:-2048}"
MDEBERTA_BATCH_SIZE="${MDEBERTA_BATCH_SIZE_14:-8}"
EMBEDDING_PRECISION="${EMBEDDING_PRECISION_14:-auto}"
COMPACT_MDEBERTA="${COMPACT_MDEBERTA_14:-1}"
ZIP_COMPRESSLEVEL="${ZIP_COMPRESSLEVEL_14:-9}"
MAX_ZIP_BYTES="${MAX_ZIP_BYTES_14:-1000000000}"
SMOKE_TEST="${SMOKE_TEST:-1}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
ZIP_PATH="${ZIP_PATH:-${PROJECT_DIR}/embeddinggemma_14_ensemble_${TIMESTAMP}.zip}"

RUNNER="${CODE_DIR}/embeddinggemma_14_submission_runner.py"
SEMANTIC_MODULE="${CODE_DIR}/embeddinggemma_14_semantic.py"
MDEBERTA_MODULE="${CODE_DIR}/mdeberta_06_multimodal.py"
LR_MODULE="${CODE_DIR}/lr_05_context_tfidf.py"
CONTEXT_MODULE="${CODE_DIR}/rf_04_context_meta.py"
WEIGHT_ARCHIVE_MODULE="${CODE_DIR}/weight_archive_int8.py"
REQUIREMENTS="${PROJECT_DIR}/requirements_embeddinggemma.txt"

for required in \
    "${RUNNER}" \
    "${SEMANTIC_MODULE}" \
    "${MDEBERTA_MODULE}" \
    "${LR_MODULE}" \
    "${CONTEXT_MODULE}" \
    "${WEIGHT_ARCHIVE_MODULE}" \
    "${REQUIREMENTS}" \
    "${ENCODER_DIR}/modules.json" \
    "${HEAD_DIR}/head.safetensors" \
    "${HEAD_DIR}/semantic_head_config.json" \
    "${MDEBERTA_DIR}/model.safetensors" \
    "${MDEBERTA_DIR}/multimodal_config.json" \
    "${LR_MODEL}"; do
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

"${PYTHON}" - "${EMBEDDING_WEIGHT}" "${MDEBERTA_WEIGHT}" "${LR_WEIGHT}" <<'PY'
import math, sys
weights = [float(value) for value in sys.argv[1:]]
if any(value < 0 for value in weights) or not math.isclose(sum(weights), 1.0, abs_tol=1e-6):
    raise SystemExit(f"Weights must be non-negative and sum to 1: {weights}")
PY

"${PYTHON}" - "${HEAD_DIR}/semantic_head_config.json" <<'PY'
import json, pathlib, sys
config = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
if not config.get("trained_on_full", False):
    raise SystemExit(
        "EmbeddingGemma head is validation-only. Run train_embeddinggemma_14.sh train-full first."
    )
PY

STAGE_DIR="$(mktemp -d "${PROJECT_DIR}/.embeddinggemma14.XXXXXX")"
cleanup() {
    if [[ -n "${STAGE_DIR:-}" && "${STAGE_DIR}" == "${PROJECT_DIR}"/.embeddinggemma14.* ]]; then
        rm -rf -- "${STAGE_DIR}"
    fi
}
trap cleanup EXIT

mkdir -p "${STAGE_DIR}/model"
cp -- "${RUNNER}" "${STAGE_DIR}/script.py"
cp -- "${SEMANTIC_MODULE}" "${STAGE_DIR}/embeddinggemma_14_semantic.py"
cp -- "${MDEBERTA_MODULE}" "${STAGE_DIR}/mdeberta_06_multimodal.py"
cp -- "${LR_MODULE}" "${STAGE_DIR}/lr_05_context_tfidf.py"
cp -- "${CONTEXT_MODULE}" "${STAGE_DIR}/rf_04_context_meta.py"
cp -- "${WEIGHT_ARCHIVE_MODULE}" "${STAGE_DIR}/weight_archive_int8.py"
cp -- "${REQUIREMENTS}" "${STAGE_DIR}/requirements.txt"
cp -a -- "${ENCODER_DIR}" "${STAGE_DIR}/model/embedding_encoder"
cp -a -- "${HEAD_DIR}" "${STAGE_DIR}/model/embedding_head"
cp -a -- "${MDEBERTA_DIR}" "${STAGE_DIR}/model/mdeberta"
cp -- "${LR_MODEL}" "${STAGE_DIR}/model/lr.joblib"

if [[ "${COMPACT_MDEBERTA}" == "1" ]]; then
    echo "Compacting mDeBERTa checkpoint with per-row INT8 transport format..."
    "${PYTHON}" "${WEIGHT_ARCHIVE_MODULE}" \
        "${STAGE_DIR}/model/mdeberta/model.safetensors" \
        "${STAGE_DIR}/model/mdeberta/model_int8.safetensors"
    rm -f -- "${STAGE_DIR}/model/mdeberta/model.safetensors"
elif [[ "${COMPACT_MDEBERTA}" != "0" ]]; then
    echo "COMPACT_MDEBERTA_14 must be 0 or 1" >&2
    exit 2
fi

"${PYTHON}" - \
    "${STAGE_DIR}/model/ensemble_config.json" \
    "${EMBEDDING_WEIGHT}" "${MDEBERTA_WEIGHT}" "${LR_WEIGHT}" \
    "${EMBEDDING_BATCH_SIZE}" "${HEAD_BATCH_SIZE}" "${MDEBERTA_BATCH_SIZE}" \
    "${EMBEDDING_PRECISION}" <<'PY'
import json, pathlib, sys
path = pathlib.Path(sys.argv[1])
path.write_text(json.dumps({
    "embeddinggemma_weight": float(sys.argv[2]),
    "mdeberta_weight": float(sys.argv[3]),
    "lr_weight": float(sys.argv[4]),
    "embedding_batch_size": int(sys.argv[5]),
    "head_batch_size": int(sys.argv[6]),
    "mdeberta_batch_size": int(sys.argv[7]),
    "embedding_precision": sys.argv[8],
}, indent=2), encoding="utf-8")
PY

if [[ "${SMOKE_TEST}" == "1" ]]; then
    mkdir -p "${STAGE_DIR}/data"
    cp -- "${DATA_DIR}/test.jsonl" "${STAGE_DIR}/data/test.jsonl"
    cp -- "${DATA_DIR}/sample_submission.csv" "${STAGE_DIR}/data/sample_submission.csv"
    echo "Running the complete ensemble with network access disabled..."
    (cd -- "${STAGE_DIR}" && \
        TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=true \
        "${PYTHON}" script.py)
    if [[ ! -s "${STAGE_DIR}/output/submission.csv" ]]; then
        echo "Offline smoke test failed" >&2
        exit 1
    fi
    rm -rf -- "${STAGE_DIR}/data" "${STAGE_DIR}/output"
fi

mkdir -p "$(dirname -- "${ZIP_PATH}")"
(cd -- "${STAGE_DIR}" && "${PYTHON}" - "${ZIP_PATH}" "${ZIP_COMPRESSLEVEL}" <<'PY'
import pathlib, sys, zipfile
zip_path = pathlib.Path(sys.argv[1])
compresslevel = int(sys.argv[2])
if not 0 <= compresslevel <= 9:
    raise SystemExit("ZIP_COMPRESSLEVEL_14 must be between 0 and 9")
with zipfile.ZipFile(
    zip_path,
    "w",
    compression=zipfile.ZIP_DEFLATED,
    compresslevel=compresslevel,
    allowZip64=True,
) as archive:
    for path in sorted(pathlib.Path(".").rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts:
            continue
        archive.write(path, arcname=path.as_posix())
PY
)

echo "Created offline experiment-14 ZIP: ${ZIP_PATH}"
du -h "${ZIP_PATH}"
"${PYTHON}" - "${ZIP_PATH}" "${MAX_ZIP_BYTES}" <<'PY'
import pathlib, sys
path = pathlib.Path(sys.argv[1])
limit = int(sys.argv[2])
size = path.stat().st_size
print(f"zip_bytes={size} limit_bytes={limit} remaining_bytes={limit-size}")
if size > limit:
    raise SystemExit(
        "ZIP is still over the configured limit. Keep the file for inspection "
        "and report the printed component sizes."
    )
PY
