#!/usr/bin/env bash
set -Eeuo pipefail

MODE="${1:-validate}"
if [[ "${MODE}" != "cache" && "${MODE}" != "validate" && "${MODE}" != "train-full" && "${MODE}" != "all" ]]; then
  echo "Usage: bash scripts/train_model30.sh {cache|validate|train-full|all}" >&2
  exit 2
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd -- "${SCRIPT_DIR}/.." && pwd)}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv_mdeberta_py311}"
PYTHON="${PYTHON:-${VENV_DIR}/bin/python}"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data}"
INIT_MODEL29="${INIT_MODEL29:-${PROJECT_DIR}/artifacts/mdeberta_29_label_graph_smoke_limit1000}"
CACHE_PATH="${CACHE_PATH_30:-${PROJECT_DIR}/cache/model30_field_cache.safetensors}"
VALID_DIR="${VALID_DIR_30:-${PROJECT_DIR}/artifacts/model30_field_aware_validation}"
FULL_DIR="${FULL_DIR_30:-${PROJECT_DIR}/artifacts/model30_field_aware_full}"
LOG_DIR="${PROJECT_DIR}/logs"
CODE="${PROJECT_DIR}/src/model30_field_aware.py"
mkdir -p "${LOG_DIR}" "${PROJECT_DIR}/cache" "${PROJECT_DIR}/artifacts" "${PROJECT_DIR}/output"

if [[ ! -x "${PYTHON}" ]]; then
  echo "Python environment not found: ${PYTHON}" >&2
  exit 1
fi
for file in "${CODE}" "${DATA_DIR}/train.jsonl" "${DATA_DIR}/train_labels.csv" \
  "${INIT_MODEL29}/model.safetensors" "${INIT_MODEL29}/label_graph_config.json" \
  "${INIT_MODEL29}/encoder_config/config.json" "${INIT_MODEL29}/tokenizer/tokenizer.json"; do
  [[ -s "${file}" ]] || { echo "Missing required file: ${file}" >&2; exit 1; }
done

run_cache() {
  local limit_args=()
  if [[ -n "${LIMIT_30:-}" ]]; then
    limit_args=(--limit "${LIMIT_30}")
  fi

  if [[ -s "${CACHE_PATH}" && -s "${CACHE_PATH%.safetensors}.json" ]]; then
    if "${PYTHON}" - "${CACHE_PATH%.safetensors}.json" "${DATA_DIR}/train.jsonl" "${MAX_LENGTH_30:-256}" "${LIMIT_30:-}" <<'PY'
import json
import pathlib
import sys

meta_path, train_path, max_length, limit = sys.argv[1:]
meta = json.loads(pathlib.Path(meta_path).read_text(encoding="utf-8"))
with pathlib.Path(train_path).open(encoding="utf-8") as handle:
    rows = sum(1 for line in handle if line.strip())
expected = min(rows, int(limit)) if limit else rows
valid = int(meta.get("rows", -1)) == expected and int(meta.get("max_length", -1)) == int(max_length)
raise SystemExit(0 if valid else 1)
PY
    then
      echo "Reusing compatible cache: ${CACHE_PATH}"
      return
    fi
    echo "Existing cache metadata does not match this run; rebuilding it."
    rm -f -- "${CACHE_PATH}" "${CACHE_PATH%.safetensors}.json"
  fi

  TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
  "${PYTHON}" "${CODE}" \
    --mode cache \
    --data-dir "${DATA_DIR}" \
    --init-model29 "${INIT_MODEL29}" \
    --cache-path "${CACHE_PATH}" \
    --max-length "${MAX_LENGTH_30:-256}" \
    --batch-size "${CACHE_BATCH_SIZE_30:-16}" \
    --precision fp16 \
    --log-steps 100 \
    "${limit_args[@]}" \
    2>&1 | tee "${LOG_DIR}/model30_cache_$(date +%Y%m%d_%H%M%S).log"
}

run_validate() {
  TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
  "${PYTHON}" "${CODE}" \
    --mode validate \
    --init-model29 "${INIT_MODEL29}" \
    --cache-path "${CACHE_PATH}" \
    --output-dir "${VALID_DIR}" \
    --epochs "${EPOCHS_30:-24}" \
    --patience "${PATIENCE_30:-5}" \
    --head-batch-size "${HEAD_BATCH_SIZE_30:-256}" \
    --head-eval-batch-size "${HEAD_EVAL_BATCH_SIZE_30:-512}" \
    --head-lr "${HEAD_LR_30:-3e-4}" \
    --valid-size "${VALID_SIZE_30:-0.10}" \
    --seed "${SEED_30:-20260715}" \
    --precision fp16 \
    2>&1 | tee "${LOG_DIR}/model30_validate_$(date +%Y%m%d_%H%M%S).log"
}

run_full() {
  local best_epoch
  best_epoch="$(${PYTHON} - "${VALID_DIR}/model30_config.json" <<'PY'
import json
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
if not path.is_file():
    raise SystemExit(f"Validation config missing: {path}")
config = json.loads(path.read_text(encoding="utf-8"))
print(max(1, int(config.get("metrics", {}).get("best_epoch", 1))))
PY
)"
  echo "Training full head for best_epoch=${best_epoch}"
  TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
  "${PYTHON}" "${CODE}" \
    --mode train-full \
    --init-model29 "${INIT_MODEL29}" \
    --cache-path "${CACHE_PATH}" \
    --output-dir "${FULL_DIR}" \
    --calibration-config "${VALID_DIR}/model30_config.json" \
    --epochs "${FULL_EPOCHS_30:-${best_epoch}}" \
    --head-batch-size "${HEAD_BATCH_SIZE_30:-256}" \
    --head-lr "${HEAD_LR_30:-3e-4}" \
    --seed "${SEED_30:-20260715}" \
    --precision fp16 \
    2>&1 | tee "${LOG_DIR}/model30_full_$(date +%Y%m%d_%H%M%S).log"

  if [[ -s "${DATA_DIR}/test.jsonl" && -s "${DATA_DIR}/sample_submission.csv" ]]; then
    TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
    "${PYTHON}" "${CODE}" \
      --mode predict \
      --data-dir "${DATA_DIR}" \
      --output-dir "${FULL_DIR}" \
      --submission-out "${PROJECT_DIR}/output/model30_submission.csv" \
      --eval-batch-size "${EVAL_BATCH_SIZE_30:-32}"
  fi
}

case "${MODE}" in
  cache) run_cache ;;
  validate) run_cache; run_validate ;;
  train-full) run_cache; run_full ;;
  all) run_cache; run_validate; run_full ;;
esac
