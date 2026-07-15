#!/usr/bin/env bash
set -Eeuo pipefail

# Label-semantic graph query model.
# Usage: bash scripts/train_mdeberta_29.sh {validate|evaluate|train-full|predict}

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd -- "${SCRIPT_DIR}/.." && pwd)}"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv_mdeberta_py311}"
PYTHON="${VENV_DIR}/bin/python"
CODE_FILE="${PROJECT_DIR}/src/mdeberta_29_label_graph.py"
MODE="${1:-validate}"
DEV_IDS="${DEV_IDS_29:-${PROJECT_DIR}/artifacts/splits/holdout_28_head_dev_ids.txt}"
FINAL_IDS="${FINAL_IDS_29:-${PROJECT_DIR}/artifacts/splits/holdout_28_final_eval_ids.txt}"
VALIDATION_DIR="${VALIDATION_DIR_29:-${PROJECT_DIR}/artifacts/mdeberta_29_label_graph_validation}"
FULL_DIR="${FULL_DIR_29:-${PROJECT_DIR}/artifacts/mdeberta_29_label_graph_full}"
HONEST_BASE="${HONEST_BASE_29:-${PROJECT_DIR}/artifacts/mdeberta_28_honest_sim_e3}"
HONEST_HEAD="${HONEST_HEAD_29:-${PROJECT_DIR}/artifacts/cached_head_28_honest_e3}"
FULL_BASE="${FULL_BASE_29:-${PROJECT_DIR}/artifacts/mdeberta_08_recency}"
FULL_HEAD="${FULL_HEAD_29:-${PROJECT_DIR}/artifacts/mdeberta_11_cached_reuse}"
SUBMISSION_OUT="${SUBMISSION_OUT_29:-${PROJECT_DIR}/output/mdeberta_29_submission.csv}"
LOG_DIR="${PROJECT_DIR}/logs"
if [[ -n "${LIMIT:-}" && -z "${VALIDATION_DIR_29:-}" ]]; then
    VALIDATION_DIR="${PROJECT_DIR}/artifacts/mdeberta_29_label_graph_smoke_limit${LIMIT}"
fi

case "${MODE}" in
    validate|evaluate|train-full|predict) ;;
    *) echo "Usage: bash scripts/train_mdeberta_29.sh {validate|evaluate|train-full|predict}" >&2; exit 2 ;;
esac
for required in "${PYTHON}" "${CODE_FILE}" "${DATA_DIR}/train.jsonl" "${DATA_DIR}/train_labels.csv"; do
    if [[ ! -s "${required}" ]]; then echo "Required file is missing or empty: ${required}" >&2; exit 1; fi
done
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/mdeberta_29_${MODE}_$(date +%Y%m%d_%H%M%S).log"

export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=true
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

COMMON_ARGS=(
    --data-dir "${DATA_DIR}"
    --semantic-dim "${SEMANTIC_DIM_29:-256}"
    --attention-heads "${ATTENTION_HEADS_29:-4}"
    --max-length "${MAX_LENGTH_29:-256}"
    --batch-size "${BATCH_SIZE_29:-16}"
    --eval-batch-size "${EVAL_BATCH_SIZE_29:-32}"
    --grad-accumulation "${GRAD_ACCUMULATION_29:-2}"
    --epochs "${EPOCHS_29:-8}"
    --head-lr "${HEAD_LR_29:-5e-4}"
    --encoder-lr "${ENCODER_LR_29:-2e-6}"
    --unfreeze-last-layers "${UNFREEZE_LAST_LAYERS_29:-0}"
    --dropout "${DROPOUT_29:-0.15}"
    --class-weight "${CLASS_WEIGHT_29:-sqrt_balanced}"
    --focal-gamma "${FOCAL_GAMMA_29:-1.0}"
    --entailment-weight "${ENTAILMENT_WEIGHT_29:-0.15}"
    --group-weight "${GROUP_WEIGHT_29:-0.10}"
    --pair-weight "${PAIR_WEIGHT_29:-0.15}"
    --prototype-weight "${PROTOTYPE_WEIGHT_29:-0.10}"
    --keyword-weight "${KEYWORD_WEIGHT_29:-0.02}"
    --distill-weight "${DISTILL_WEIGHT_29:-0.05}"
    --pair-margin "${PAIR_MARGIN_29:-0.30}"
    --min-dev-gain "${MIN_DEV_GAIN_29:-0.008}"
    --patience "${PATIENCE_29:-3}"
    --precision "${PRECISION_29:-fp16}"
    --seed "${SEED_29:-42}"
    --log-steps "${LOG_STEPS_29:-100}"
    --num-workers "${NUM_WORKERS_29:-0}"
)
if [[ -n "${LIMIT:-}" ]]; then
    COMMON_ARGS+=(--limit "${LIMIT}")
fi

echo "model=29 mode=${MODE} label_semantics=on action_graph=fold_local token_cross_attention=on"
echo "epochs=${EPOCHS_29:-8} batch=${BATCH_SIZE_29:-16} grad_accum=${GRAD_ACCUMULATION_29:-2} unfreeze_last=${UNFREEZE_LAST_LAYERS_29:-0}"
echo "log=${LOG_FILE}"

case "${MODE}" in
    validate)
        for required in "${HONEST_BASE}/model.safetensors" "${HONEST_HEAD}/head.safetensors" "${DEV_IDS}" "${FINAL_IDS}"; do
            if [[ ! -s "${required}" ]]; then echo "Required file is missing: ${required}" >&2; exit 1; fi
        done
        SPLIT_ARGS=()
        if [[ -z "${LIMIT:-}" ]]; then
            SPLIT_ARGS+=(--validation-ids "${DEV_IDS}" --exclude-ids "${FINAL_IDS}")
        else
            echo "LIMIT is set: using a random session split for smoke validation"
        fi
        PYTHONUNBUFFERED=1 "${PYTHON}" "${CODE_FILE}" \
            --mode validate --base-model-dir "${HONEST_BASE}" --base-head-dir "${HONEST_HEAD}" \
            --output-dir "${VALIDATION_DIR}" \
            "${COMMON_ARGS[@]}" "${SPLIT_ARGS[@]}" 2>&1 | tee "${LOG_FILE}"
        ;;
    evaluate)
        for required in "${VALIDATION_DIR}/model.safetensors" "${FINAL_IDS}"; do
            if [[ ! -s "${required}" ]]; then echo "Required file is missing: ${required}" >&2; exit 1; fi
        done
        PYTHONUNBUFFERED=1 "${PYTHON}" "${CODE_FILE}" \
            --mode evaluate --output-dir "${VALIDATION_DIR}" --evaluation-ids "${FINAL_IDS}" \
            "${COMMON_ARGS[@]}" 2>&1 | tee "${LOG_FILE}"
        ;;
    train-full)
        for required in "${FULL_BASE}/model.safetensors" "${FULL_HEAD}/head.safetensors" "${VALIDATION_DIR}/label_graph_config.json"; do
            if [[ ! -s "${required}" ]]; then echo "Required file is missing: ${required}" >&2; exit 1; fi
        done
        "${PYTHON}" - "${VALIDATION_DIR}/label_graph_config.json" <<'PY'
import json, pathlib, sys
config = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
if not config.get("metrics", {}).get("approved", False):
    raise SystemExit("Experiment 29 validation quality gate did not pass")
print("validation_quality_gate=PASS")
PY
        PYTHONUNBUFFERED=1 "${PYTHON}" "${CODE_FILE}" \
            --mode train-full --base-model-dir "${FULL_BASE}" --base-head-dir "${FULL_HEAD}" \
            --output-dir "${FULL_DIR}" \
            --calibration-artifact "${VALIDATION_DIR}" "${COMMON_ARGS[@]}" 2>&1 | tee "${LOG_FILE}"
        ;;
    predict)
        for required in "${FULL_DIR}/model.safetensors" "${DATA_DIR}/test.jsonl" "${DATA_DIR}/sample_submission.csv"; do
            if [[ ! -s "${required}" ]]; then echo "Required file is missing: ${required}" >&2; exit 1; fi
        done
        PYTHONUNBUFFERED=1 "${PYTHON}" "${CODE_FILE}" \
            --mode predict --output-dir "${FULL_DIR}" --submission-out "${SUBMISSION_OUT}" \
            "${COMMON_ARGS[@]}" 2>&1 | tee "${LOG_FILE}"
        ;;
esac
echo "Completed: model=29, mode=${MODE}"
