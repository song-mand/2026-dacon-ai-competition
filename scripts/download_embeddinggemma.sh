#!/usr/bin/env bash
set -Eeuo pipefail

# One-time online preparation for the gated google/embeddinggemma-300m model.
# Usage: bash scripts/download_embeddinggemma.sh {download|prepare|all}

PROJECT_DIR="${PROJECT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv_mdeberta_py311}"
PYTHON="${VENV_DIR}/bin/python"
MODE="${1:-all}"
RAW_DIR="${RAW_EMBEDDINGGEMMA_DIR_14:-${PROJECT_DIR}/artifacts/pretrained/embeddinggemma-300m-f32}"
OFFLINE_DIR="${EMBEDDINGGEMMA_DIR_14:-${PROJECT_DIR}/artifacts/pretrained/embeddinggemma-300m-bf16}"
PREPARE_DTYPE="${PREPARE_DTYPE_14:-bf16}"

if [[ "${MODE}" != "download" && "${MODE}" != "prepare" && "${MODE}" != "all" ]]; then
    echo "Usage: bash scripts/download_embeddinggemma.sh {download|prepare|all}" >&2
    exit 2
fi
if [[ ! -x "${PYTHON}" ]]; then
    echo "Missing environment: ${VENV_DIR}" >&2
    echo "Run: bash scripts/setup_embeddinggemma.sh" >&2
    exit 1
fi

download_model() {
    echo "Downloading gated model google/embeddinggemma-300m to: ${RAW_DIR}"
    echo "You must first accept the Gemma license on the Hugging Face model page."
    mkdir -p "${RAW_DIR}"
    env -u TRANSFORMERS_OFFLINE -u HF_HUB_OFFLINE "${PYTHON}" - "${RAW_DIR}" <<'PY'
import os
import sys
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="google/embeddinggemma-300m",
    local_dir=sys.argv[1],
    token=os.environ.get("HF_TOKEN") or True,
)
PY
}

prepare_model() {
    if [[ ! -s "${RAW_DIR}/model.safetensors" ]]; then
        echo "Downloaded model is missing: ${RAW_DIR}/model.safetensors" >&2
        exit 1
    fi
    EXTRA_ARGS=()
    if [[ "${OVERWRITE_PREPARED_14:-0}" == "1" ]]; then
        EXTRA_ARGS+=(--overwrite)
    fi
    TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 "${PYTHON}" \
        "${PROJECT_DIR}/src/prepare_embeddinggemma_offline.py" \
        --source-dir "${RAW_DIR}" \
        --output-dir "${OFFLINE_DIR}" \
        --dtype "${PREPARE_DTYPE}" \
        "${EXTRA_ARGS[@]}"
}

if [[ "${MODE}" == "download" || "${MODE}" == "all" ]]; then
    download_model
fi
if [[ "${MODE}" == "prepare" || "${MODE}" == "all" ]]; then
    prepare_model
fi

echo "Offline EmbeddingGemma directory: ${OFFLINE_DIR}"
