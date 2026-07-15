#!/usr/bin/env bash
set -Eeuo pipefail

# Train experiment 06 on the local NVIDIA GPU.
#
# Usage:
#   bash scripts/train_mdeberta.sh validate
#   bash scripts/train_mdeberta.sh train-full
#
# RTX 3060 12GB tested defaults: batch=4, accumulation=8, fp16.

PROJECT_DIR="${PROJECT_DIR:-/home/soohyun/2026 ai 경진대회}"
CODE_DIR="${CODE_DIR:-${PROJECT_DIR}/src}"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv_mdeberta_py311}"
RUN_MODE="${1:-validate}"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

CODE_FILE="${CODE_DIR}/mdeberta_06_multimodal.py"
REQUIREMENTS_FILE="${PROJECT_DIR}/requirements_mdeberta.txt"
OUTPUT_DIR="${OUTPUT_DIR_06:-${PROJECT_DIR}/artifacts/mdeberta_06}"
LOG_DIR="${PROJECT_DIR}/logs"
HF_CACHE_DIR="${HF_HOME_06:-${PROJECT_DIR}/.cache/huggingface}"

if [[ "${RUN_MODE}" != "validate" && "${RUN_MODE}" != "train-full" ]]; then
    echo "Usage: bash scripts/train_mdeberta.sh {validate|train-full}" >&2
    exit 2
fi
if [[ ! -s "${CODE_FILE}" ]]; then
    CODE_FILE="${SCRIPT_DIR}/../src/mdeberta_06_multimodal.py"
fi
if [[ ! -s "${CODE_FILE}" ]]; then
    echo "Missing or empty model code: mdeberta_06_multimodal.py" >&2
    exit 1
fi
if [[ ! -s "${REQUIREMENTS_FILE}" ]]; then
    REQUIREMENTS_FILE="${SCRIPT_DIR}/../requirements_mdeberta.txt"
fi
if [[ ! -s "${REQUIREMENTS_FILE}" ]]; then
    echo "Missing or empty requirements_mdeberta.txt" >&2
    exit 1
fi
for required_file in train.jsonl train_labels.csv; do
    if [[ ! -s "${DATA_DIR}/${required_file}" ]]; then
        echo "Missing or empty data file: ${DATA_DIR}/${required_file}" >&2
        exit 1
    fi
done
if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "nvidia-smi was not found; CUDA GPU training is required." >&2
    exit 1
fi

mkdir -p "${PROJECT_DIR}/artifacts" "${LOG_DIR}" "${HF_CACHE_DIR}"
if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
    echo "Creating Transformer virtual environment: ${VENV_DIR}"
    python3.11 -m venv "${VENV_DIR}"
fi
PYTHON="${VENV_DIR}/bin/python"
if ! "${PYTHON}" -c "import torch, transformers, sentencepiece, google.protobuf, safetensors, sklearn" >/dev/null 2>&1; then
    echo "Installing Transformer dependencies..."
    "${PYTHON}" -m pip install --upgrade pip
    "${PYTHON}" -m pip install -r "${REQUIREMENTS_FILE}"
fi
if ! "${PYTHON}" -c "import torch; assert torch.cuda.is_available(), 'PyTorch cannot access CUDA'; print(torch.cuda.get_device_name(0))"; then
    echo "Installed PyTorch cannot access the NVIDIA GPU." >&2
    exit 1
fi

EXTRA_ARGS=()
if [[ -n "${LIMIT:-}" ]]; then
    EXTRA_ARGS+=(--limit "${LIMIT}")
fi

LOG_FILE="${LOG_DIR}/mdeberta_06_${RUN_MODE}_$(date +%Y%m%d_%H%M%S).log"
echo "model=06 mode=${RUN_MODE} code=${CODE_FILE}"
echo "artifact=${OUTPUT_DIR}"
echo "log=${LOG_FILE}"

export HF_HOME="${HF_CACHE_DIR}"
export TOKENIZERS_PARALLELISM=true
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PYTHONHASHSEED=42 PYTHONUNBUFFERED=1 "${PYTHON}" "${CODE_FILE}" \
    --data-dir "${DATA_DIR}" \
    --mode "${RUN_MODE}" \
    --model-name "${MODEL_NAME_06:-microsoft/mdeberta-v3-base}" \
    --output-dir "${OUTPUT_DIR}" \
    --epochs "${EPOCHS_06:-3}" \
    --batch-size "${BATCH_SIZE_06:-4}" \
    --eval-batch-size "${EVAL_BATCH_SIZE_06:-8}" \
    --grad-accumulation "${GRAD_ACCUMULATION_06:-8}" \
    --max-length "${MAX_LENGTH_06:-512}" \
    --recent-events "${RECENT_EVENTS_06:-6}" \
    --max-actions "${MAX_ACTIONS_06:-6}" \
    --encoder-lr "${ENCODER_LR_06:-2e-5}" \
    --head-lr "${HEAD_LR_06:-5e-4}" \
    --class-weight "${CLASS_WEIGHT_06:-balanced}" \
    --precision "${PRECISION_06:-fp16}" \
    --num-workers "${NUM_WORKERS_06:-0}" \
    --log-steps "${LOG_STEPS_06:-100}" \
    "${EXTRA_ARGS[@]}" 2>&1 | tee "${LOG_FILE}"

echo "Completed: model=06, mode=${RUN_MODE}"
