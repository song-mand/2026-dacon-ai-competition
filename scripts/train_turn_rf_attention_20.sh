#!/usr/bin/env bash
set -Eeuo pipefail

# Experiment 20: one-pass mDeBERTa turn attention + session-OOF RF expert.
# Usage: bash scripts/train_turn_rf_attention_20.sh {validate|train-full|calibrate|predict}

PROJECT_DIR="${PROJECT_DIR:-/home/soohyun/2026 ai 경진대회}"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv_mdeberta_py311}"
MODE="${1:-validate}"
CODE_FILE="${PROJECT_DIR}/src/turn_rf_attention_20.py"
VALIDATION_DIR="${VALIDATION_DIR_20:-${PROJECT_DIR}/artifacts/turn_rf_attention_20_validation}"
MODEL_DIR="${MODEL_DIR_20:-${PROJECT_DIR}/artifacts/turn_rf_attention_20_full}"
SUBMISSION_OUT="${SUBMISSION_OUT_20:-${PROJECT_DIR}/output/turn_rf_attention_20_submission.csv}"
LOG_DIR="${PROJECT_DIR}/logs"
PYTHON="${VENV_DIR}/bin/python"

case "${MODE}" in
    validate)
        OUTPUT_DIR="${VALIDATION_DIR}"
        DEFAULT_INIT="${PROJECT_DIR}/artifacts/mdeberta_09_validate"
        ;;
    train-full)
        OUTPUT_DIR="${MODEL_DIR}"
        if [[ -s "${VALIDATION_DIR}/turn_rf_config.json" ]]; then
            DEFAULT_INIT="${VALIDATION_DIR}"
        else
            DEFAULT_INIT="${PROJECT_DIR}/artifacts/mdeberta_09_validate"
        fi
        ;;
    calibrate)
        OUTPUT_DIR="${VALIDATION_DIR}"
        DEFAULT_INIT="none"
        ;;
    predict)
        OUTPUT_DIR="${MODEL_DIR}"
        DEFAULT_INIT="none"
        ;;
    *)
        echo "Usage: bash scripts/train_turn_rf_attention_20.sh {validate|train-full|calibrate|predict}" >&2
        exit 2
        ;;
esac
INIT_ARTIFACT="${INIT_ARTIFACT_20:-${DEFAULT_INIT}}"

for required in "${CODE_FILE}" "${DATA_DIR}/train.jsonl" "${DATA_DIR}/train_labels.csv"; do
    if [[ ! -s "${required}" ]]; then
        echo "Required file is missing or empty: ${required}" >&2
        exit 1
    fi
done
if [[ ! -x "${PYTHON}" ]]; then
    echo "Missing Python environment: ${VENV_DIR}" >&2
    exit 1
fi
if [[ "${MODE}" == "validate" || "${MODE}" == "train-full" ]]; then
    for required in \
        "${INIT_ARTIFACT}/model.safetensors" \
        "${INIT_ARTIFACT}/encoder_config/config.json" \
        "${INIT_ARTIFACT}/tokenizer/tokenizer.json"; do
        if [[ ! -s "${required}" ]]; then
            echo "Required warm-start artifact is missing: ${required}" >&2
            exit 1
        fi
    done
elif [[ "${MODE}" == "predict" ]]; then
    for required in \
        "${MODEL_DIR}/model.safetensors" \
        "${MODEL_DIR}/turn_rf_config.json" \
        "${MODEL_DIR}/rf_expert.joblib" \
        "${DATA_DIR}/test.jsonl" \
        "${DATA_DIR}/sample_submission.csv"; do
        if [[ ! -s "${required}" ]]; then
            echo "Required prediction file is missing: ${required}" >&2
            exit 1
        fi
    done
else
    for required in \
        "${VALIDATION_DIR}/model.safetensors" \
        "${VALIDATION_DIR}/turn_rf_config.json" \
        "${VALIDATION_DIR}/rf_expert.joblib"; do
        if [[ ! -s "${required}" ]]; then
            echo "Required calibration file is missing: ${required}" >&2
            exit 1
        fi
    done
fi

EXTRA_ARGS=()
if [[ -n "${LIMIT:-}" ]]; then
    EXTRA_ARGS+=(--limit "${LIMIT}")
fi
if [[ "${MODE}" == "validate" || "${MODE}" == "train-full" ]]; then
    EXTRA_ARGS+=(--init-artifact "${INIT_ARTIFACT}" --output-dir "${OUTPUT_DIR}")
fi

mkdir -p "${LOG_DIR}" "${OUTPUT_DIR}" "$(dirname -- "${SUBMISSION_OUT}")"
LOG_FILE="${LOG_DIR}/turn_rf_attention_20_${MODE}_$(date +%Y%m%d_%H%M%S).log"
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=true
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "model=20 mode=${MODE} output=${OUTPUT_DIR}"
echo "init=${INIT_ARTIFACT} one_encoder_pass=true rf_oof_folds=${RF_FOLDS_20:-5}"
echo "epochs=${EPOCHS_20:-1} batch=${BATCH_SIZE_20:-4} grad_accum=${GRAD_ACCUMULATION_20:-8}"
echo "max_length=${MAX_LENGTH_20:-512} current=${MAX_CURRENT_LENGTH_20:-192} events=${MAX_EVENTS_20:-6}"
echo "train_last_layers=${TRAIN_LAST_ENCODER_LAYERS_20:-4} log=${LOG_FILE}"

if [[ "${MODE}" == "calibrate" ]]; then
    TARGET_MODEL_DIR="${VALIDATION_DIR}"
else
    TARGET_MODEL_DIR="${MODEL_DIR}"
fi

PYTHONHASHSEED="${SEED_20:-42}" PYTHONUNBUFFERED=1 "${PYTHON}" "${CODE_FILE}" "${MODE}" \
    --data-dir "${DATA_DIR}" \
    --model-dir "${TARGET_MODEL_DIR}" \
    --submission-out "${SUBMISSION_OUT}" \
    --epochs "${EPOCHS_20:-1}" \
    --batch-size "${BATCH_SIZE_20:-4}" \
    --eval-batch-size "${EVAL_BATCH_SIZE_20:-8}" \
    --grad-accumulation "${GRAD_ACCUMULATION_20:-8}" \
    --max-length "${MAX_LENGTH_20:-512}" \
    --max-current-length "${MAX_CURRENT_LENGTH_20:-192}" \
    --max-event-length "${MAX_EVENT_LENGTH_20:-96}" \
    --max-events "${MAX_EVENTS_20:-6}" \
    --max-actions "${MAX_ACTIONS_20:-6}" \
    --attention-dim "${ATTENTION_DIM_20:-192}" \
    --dropout "${DROPOUT_20:-0.2}" \
    --train-last-encoder-layers "${TRAIN_LAST_ENCODER_LAYERS_20:-4}" \
    --encoder-lr "${ENCODER_LR_20:-7e-6}" \
    --head-lr "${HEAD_LR_20:-3e-4}" \
    --weight-decay "${WEIGHT_DECAY_20:-0.01}" \
    --warmup-ratio "${WARMUP_RATIO_20:-0.05}" \
    --class-weight "${CLASS_WEIGHT_20:-sqrt_balanced}" \
    --focal-gamma "${FOCAL_GAMMA_20:-1.0}" \
    --label-smoothing "${LABEL_SMOOTHING_20:-0.03}" \
    --group-loss-weight "${GROUP_LOSS_WEIGHT_20:-0.1}" \
    --soft-macro-weight "${SOFT_MACRO_WEIGHT_20:-0.05}" \
    --max-grad-norm "${MAX_GRAD_NORM_20:-1.0}" \
    --precision "${PRECISION_20:-fp16}" \
    --valid-size "${VALID_SIZE_20:-0.2}" \
    --calibration-rounds "${CALIBRATION_ROUNDS_20:-2}" \
    --calibration-max-abs "${CALIBRATION_MAX_ABS_20:-0.6}" \
    --calibration-step "${CALIBRATION_STEP_20:-0.1}" \
    --rf-folds "${RF_FOLDS_20:-5}" \
    --rf-estimators "${RF_ESTIMATORS_20:-160}" \
    --rf-max-depth "${RF_MAX_DEPTH_20:-18}" \
    --rf-min-samples-leaf "${RF_MIN_SAMPLES_LEAF_20:-4}" \
    --rf-word-bins "${RF_WORD_BINS_20:-128}" \
    --rf-bigram-bins "${RF_BIGRAM_BINS_20:-64}" \
    --rf-jobs "${RF_JOBS_20:--1}" \
    --seed "${SEED_20:-42}" \
    --log-steps "${LOG_STEPS_20:-100}" \
    --num-workers "${NUM_WORKERS_20:-0}" \
    "${EXTRA_ARGS[@]}" 2>&1 | tee "${LOG_FILE}"

echo "Completed: model=20, mode=${MODE}"
