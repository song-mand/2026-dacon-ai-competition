#!/usr/bin/env bash
set -Eeuo pipefail

# Honest fixed-sim holdout from the untouched local mDeBERTa checkpoint.
# Usage: bash scripts/train_honest_baseline_28.sh {prepare|validate}

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd -- "${SCRIPT_DIR}/.." && pwd)}"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv_mdeberta_py311}"
MODE="${1:-validate}"
PYTHON="${VENV_DIR}/bin/python"
CODE_FILE="${PROJECT_DIR}/src/mdeberta_06_multimodal.py"
PREPARE_FILE="${PROJECT_DIR}/analysis/prepare_holdout_28.py"
MANIFEST="${VALIDATION_IDS_28:-${PROJECT_DIR}/artifacts/splits/holdout_28_sim_ids.txt}"
HEAD_DEV_MANIFEST="${HEAD_DEV_IDS_28:-${PROJECT_DIR}/artifacts/splits/holdout_28_head_dev_ids.txt}"
FINAL_EVAL_MANIFEST="${FINAL_EVAL_IDS_28:-${PROJECT_DIR}/artifacts/splits/holdout_28_final_eval_ids.txt}"
OUTPUT_DIR="${OUTPUT_DIR_28:-${PROJECT_DIR}/artifacts/mdeberta_28_honest_sim}"
INIT_ARTIFACT="${INIT_ARTIFACT_28:-}"
LOG_DIR="${PROJECT_DIR}/logs"
HF_ROOT="${HF_HOME_28:-${PROJECT_DIR}/.cache/huggingface}"

if [[ "${MODE}" != "prepare" && "${MODE}" != "validate" ]]; then
    echo "Usage: bash scripts/train_honest_baseline_28.sh {prepare|validate}" >&2
    exit 2
fi
for required in "${PYTHON}" "${CODE_FILE}" "${PREPARE_FILE}" "${DATA_DIR}/train.jsonl" "${DATA_DIR}/train_labels.csv"; do
    if [[ ! -s "${required}" ]]; then
        echo "Required file is missing or empty: ${required}" >&2
        exit 1
    fi
done

if [[ "${MODE}" == "prepare" ]]; then
    "${PYTHON}" "${PREPARE_FILE}" \
        --train-jsonl "${DATA_DIR}/train.jsonl" \
        --output "${MANIFEST}" \
        --dev-output "${HEAD_DEV_MANIFEST}" \
        --eval-output "${FINAL_EVAL_MANIFEST}" \
        --valid-size "${VALID_SIZE_28:-0.2}" \
        --seed "${SPLIT_SEED_28:-2028}"
    exit 0
fi
if [[ ! -s "${MANIFEST}" ]]; then
    echo "Run prepare first; missing manifest: ${MANIFEST}" >&2
    exit 1
fi

MODEL_SNAPSHOT="${MODEL_SNAPSHOT_28:-}"
if [[ -z "${MODEL_SNAPSHOT}" ]]; then
    MODEL_FILE="$(find "${HF_ROOT}/hub/models--microsoft--mdeberta-v3-base/snapshots" -maxdepth 2 -type l -name pytorch_model.bin -print -quit)"
    if [[ -z "${MODEL_FILE}" ]]; then
        echo "Untouched mDeBERTa snapshot is missing under: ${HF_ROOT}" >&2
        exit 1
    fi
    MODEL_SNAPSHOT="$(dirname -- "${MODEL_FILE}")"
fi

INIT_ARGS=()
if [[ -n "${INIT_ARTIFACT}" ]]; then
    if [[ ! -s "${INIT_ARTIFACT}/model.safetensors" ]]; then
        echo "Warm-start artifact is missing: ${INIT_ARTIFACT}" >&2
        exit 1
    fi
    INIT_ARGS+=(--init-artifact "${INIT_ARTIFACT}")
fi

mkdir -p "${OUTPUT_DIR}" "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/mdeberta_28_honest_validate_$(date +%Y%m%d_%H%M%S).log"
export HF_HOME="${HF_ROOT}"
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=true
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "model=28 stage=honest_baseline source_checkpoint=${MODEL_SNAPSHOT}"
echo "warm_start=${INIT_ARTIFACT:-none}"
echo "train=remaining_sim+all_au validation=fixed_sim manifest=${MANIFEST}"
echo "epochs=${EPOCHS_28:-1} max_length=${MAX_LENGTH_28:-256} batch=${BATCH_SIZE_28:-4} grad_accum=${GRAD_ACCUMULATION_28:-8}"
echo "output=${OUTPUT_DIR} log=${LOG_FILE}"

PYTHONHASHSEED="${SEED_28:-42}" PYTHONUNBUFFERED=1 "${PYTHON}" "${CODE_FILE}" \
    --data-dir "${DATA_DIR}" \
    --mode validate \
    --model-name "${MODEL_SNAPSHOT}" \
    --output-dir "${OUTPUT_DIR}" \
    --experiment-name 28_honest_fixed_sim_baseline \
    --history-recency-markers \
    --validation-ids "${MANIFEST}" \
    --epochs "${EPOCHS_28:-1}" \
    --batch-size "${BATCH_SIZE_28:-4}" \
    --eval-batch-size "${EVAL_BATCH_SIZE_28:-8}" \
    --grad-accumulation "${GRAD_ACCUMULATION_28:-8}" \
    --max-length "${MAX_LENGTH_28:-256}" \
    --recent-events "${RECENT_EVENTS_28:-6}" \
    --max-actions "${MAX_ACTIONS_28:-6}" \
    --encoder-lr "${ENCODER_LR_28:-1e-5}" \
    --head-lr "${HEAD_LR_28:-3e-4}" \
    --weight-decay "${WEIGHT_DECAY_28:-0.01}" \
    --warmup-ratio "${WARMUP_RATIO_28:-0.03}" \
    --label-smoothing "${LABEL_SMOOTHING_28:-0.05}" \
    --class-weight "${CLASS_WEIGHT_28:-balanced}" \
    --dropout "${DROPOUT_28:-0.2}" \
    --aux-group-weight "${AUX_GROUP_WEIGHT_28:-0.2}" \
    --max-grad-norm "${MAX_GRAD_NORM_28:-1.0}" \
    --precision "${PRECISION_28:-fp16}" \
    --seed "${SEED_28:-42}" \
    --log-steps "${LOG_STEPS_28:-100}" \
    --num-workers "${NUM_WORKERS_28:-0}" \
    "${INIT_ARGS[@]}" \
    2>&1 | tee "${LOG_FILE}"

echo "Completed: model=28, stage=honest_baseline"
