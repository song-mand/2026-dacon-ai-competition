#!/usr/bin/env bash
set -Eeuo pipefail

# Install experiment-14 dependencies into the existing Transformer venv.

PROJECT_DIR="${PROJECT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv_mdeberta_py311}"
PYTHON_BIN="${PYTHON_BIN:-python3.11}"

if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
    if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
        echo "Missing ${PYTHON_BIN}. Install Python 3.11 first." >&2
        exit 1
    fi
    "${PYTHON_BIN}" -m venv "${VENV_DIR}"
fi

"${VENV_DIR}/bin/python" -m pip install --upgrade pip wheel
"${VENV_DIR}/bin/python" -m pip install -r "${PROJECT_DIR}/requirements_embeddinggemma.txt"
"${VENV_DIR}/bin/python" - <<'PY'
import sentence_transformers, torch, transformers
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
print("transformers", transformers.__version__)
print("sentence_transformers", sentence_transformers.__version__)
PY

echo "EmbeddingGemma environment is ready: ${VENV_DIR}"
