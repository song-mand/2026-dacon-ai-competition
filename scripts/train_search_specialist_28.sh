#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd -- "${SCRIPT_DIR}/.." && pwd)}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv_mdeberta_py311}"
MODE="${1:-train}"
PYTHON="${VENV_DIR}/bin/python"

PYTHONPATH="${PROJECT_DIR}/src" "${PYTHON}" "${PROJECT_DIR}/src/search_specialist_28.py" "${MODE}" \
    --data-dir "${PROJECT_DIR}/data" \
    --cache "${CACHE_PATH_28:-${PROJECT_DIR}/artifacts/cache/fusion_28_honest_e3.safetensors}" \
    --head-dir "${HEAD_DIR_28:-${PROJECT_DIR}/artifacts/cached_head_28_honest_e3}" \
    --dev-ids "${HEAD_DEV_IDS_28:-${PROJECT_DIR}/artifacts/splits/holdout_28_head_dev_ids.txt}" \
    --eval-ids "${FINAL_EVAL_IDS_28:-${PROJECT_DIR}/artifacts/splits/holdout_28_final_eval_ids.txt}" \
    --output-dir "${SPECIALIST_DIR_28:-${PROJECT_DIR}/artifacts/search_specialist_28}" \
    --hidden-dim "${SPECIALIST_HIDDEN_28:-192}" \
    --dropout "${SPECIALIST_DROPOUT_28:-0.2}" \
    --epochs "${SPECIALIST_EPOCHS_28:-30}" \
    --batch-size "${SPECIALIST_BATCH_28:-512}" \
    --eval-batch-size "${SPECIALIST_EVAL_BATCH_28:-2048}" \
    --learning-rate "${SPECIALIST_LR_28:-8e-4}" \
    --weight-decay "${SPECIALIST_WEIGHT_DECAY_28:-1e-3}" \
    --label-smoothing "${SPECIALIST_LABEL_SMOOTHING_28:-0.03}" \
    --patience "${SPECIALIST_PATIENCE_28:-5}" \
    --seed "${SPECIALIST_SEED_28:-42}"
