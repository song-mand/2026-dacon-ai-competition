#!/usr/bin/env bash
set -Eeuo pipefail

# Download the public Apache-2.0 Qwen3 embedding checkpoint once.

PROJECT_DIR="${PROJECT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv_mdeberta_py311}"
PYTHON="${VENV_DIR}/bin/python"
BASE_DIR="${QWEN3_BASE_DIR_15:-${PROJECT_DIR}/artifacts/pretrained/qwen3-embedding-0.6b}"

if [[ ! -x "${PYTHON}" ]]; then
    echo "Missing environment: ${VENV_DIR}" >&2
    exit 1
fi
mkdir -p "${BASE_DIR}"
echo "Downloading Qwen/Qwen3-Embedding-0.6B to: ${BASE_DIR}"
echo "HF_HUB_DISABLE_XET=${HF_HUB_DISABLE_XET:-1} (HTTP fallback avoids prior Xet hash errors)"
env -u TRANSFORMERS_OFFLINE -u HF_HUB_OFFLINE \
    HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}" \
    "${PYTHON}" - "${BASE_DIR}" <<'PY'
import os, sys
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="Qwen/Qwen3-Embedding-0.6B",
    local_dir=sys.argv[1],
    token=os.environ.get("HF_TOKEN") or None,
    max_workers=4,
)
PY

for required in model.safetensors config.json tokenizer.json; do
    if [[ ! -s "${BASE_DIR}/${required}" ]]; then
        echo "Downloaded checkpoint is incomplete: ${BASE_DIR}/${required}" >&2
        exit 1
    fi
done
ls -lh "${BASE_DIR}/model.safetensors" "${BASE_DIR}/tokenizer.json"
echo "Qwen3 base model is ready: ${BASE_DIR}"
