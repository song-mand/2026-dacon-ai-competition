#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_DIR="${PROJECT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
VENV_DIR="${VENV_DIR_17:-${PROJECT_DIR}/.venv_qwen_teacher17_py311}"
PYTHON_BIN="${PYTHON_BIN:-python3.11}"
REQUIREMENTS="${PROJECT_DIR}/requirements_qwen_teacher17.txt"
export PIP_NO_CACHE_DIR="${PIP_NO_CACHE_DIR:-1}"

if [[ ! -s "${REQUIREMENTS}" ]]; then
    echo "Required file is missing or empty: ${REQUIREMENTS}" >&2
    exit 1
fi
if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
    "${PYTHON_BIN}" -m venv "${VENV_DIR}"
fi

"${VENV_DIR}/bin/python" -m pip install --upgrade pip wheel
"${VENV_DIR}/bin/python" -m pip install -r "${REQUIREMENTS}"
"${VENV_DIR}/bin/python" - <<'PY'
import importlib.metadata
import torch
import transformers

print("torch", torch.__version__, "cuda", torch.cuda.is_available())
print("transformers", transformers.__version__)
print("autoawq", importlib.metadata.version("autoawq"))
if not torch.cuda.is_available():
    raise SystemExit("CUDA is not available in the Qwen teacher environment")
PY
"${VENV_DIR}/bin/python" -m pytest -q \
    "${PROJECT_DIR}/tests/test_local_qwen_teacher_17.py"

echo "Completed: Qwen teacher 17 environment at ${VENV_DIR}"
