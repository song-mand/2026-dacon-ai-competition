#!/usr/bin/env bash
set -Eeuo pipefail

# Build the frozen experiment-28 e3 encoder + macro-head offline submission ZIP.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd -- "${SCRIPT_DIR}/.." && pwd)}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv_mdeberta_py311}"
PYTHON="${VENV_DIR}/bin/python"
BASE_MODEL_DIR="${BASE_MODEL_DIR_28:-${PROJECT_DIR}/artifacts/mdeberta_28_honest_sim_e3}"
HEAD_DIR="${HEAD_DIR_28:-${PROJECT_DIR}/artifacts/cached_head_28_honest_e3}"
SMOKE_TEST="${SMOKE_TEST:-1}"
ZIP_LIMIT_BYTES="${ZIP_LIMIT_BYTES_28:-1000000000}"
ZIP_PATH="${ZIP_PATH:-${PROJECT_DIR}/mdeberta_28_honest_e3_$(date +%Y%m%d_%H%M%S).zip}"

for required in \
    "${PYTHON}" \
    "${PROJECT_DIR}/src/mdeberta_28_submission_runner.py" \
    "${PROJECT_DIR}/src/mdeberta_11_cached_reuse.py" \
    "${PROJECT_DIR}/src/mdeberta_06_multimodal.py" \
    "${PROJECT_DIR}/requirements_mdeberta.txt" \
    "${BASE_MODEL_DIR}/model.safetensors" \
    "${BASE_MODEL_DIR}/multimodal_config.json" \
    "${BASE_MODEL_DIR}/encoder_config/config.json" \
    "${BASE_MODEL_DIR}/tokenizer/tokenizer.json" \
    "${HEAD_DIR}/head.safetensors" \
    "${HEAD_DIR}/cached_head_config.json"; do
    if [[ ! -s "${required}" ]]; then
        echo "Required file is missing or empty: ${required}" >&2
        exit 1
    fi
done
if [[ -e "${ZIP_PATH}" ]]; then
    echo "Refusing to overwrite: ${ZIP_PATH}" >&2
    exit 1
fi

verify_sha256() {
    local expected="$1"
    local path="$2"
    local actual
    actual="$(sha256sum -- "${path}" | cut -d ' ' -f 1)"
    if [[ "${actual}" != "${expected}" ]]; then
        echo "Frozen artifact checksum mismatch: ${path}" >&2
        echo "expected=${expected}" >&2
        echo "actual=${actual}" >&2
        exit 1
    fi
}
verify_sha256 "1ba6ea8f69a813938bb779970626cb96164cd1e18ac058b97846c42496c02874" "${BASE_MODEL_DIR}/model.safetensors"
verify_sha256 "35a557a9dc8c96a870ebd3d137934e5c1b257318eeb90e1cc4ccfb8a7d30d5d8" "${BASE_MODEL_DIR}/multimodal_config.json"
verify_sha256 "aa33754122303df416a4ca1cfe2abfe88b34b5a5a12514226d676748a58fb867" "${HEAD_DIR}/head.safetensors"
verify_sha256 "de5d9cdc0f37ea92d2dca3c1ccb8cbce94ed5dab61e486c0d8cda25d5af82d52" "${HEAD_DIR}/cached_head_config.json"

STAGE_DIR="$(mktemp -d "${PROJECT_DIR}/.mdeberta28.XXXXXX")"
cleanup() {
    if [[ -n "${STAGE_DIR:-}" && "${STAGE_DIR}" == "${PROJECT_DIR}"/.mdeberta28.* ]]; then
        rm -rf -- "${STAGE_DIR}"
    fi
}
trap cleanup EXIT

mkdir -p "${STAGE_DIR}/model"
cp -- "${PROJECT_DIR}/src/mdeberta_28_submission_runner.py" "${STAGE_DIR}/script.py"
cp -- "${PROJECT_DIR}/src/mdeberta_11_cached_reuse.py" "${STAGE_DIR}/mdeberta_11_cached_reuse.py"
cp -- "${PROJECT_DIR}/src/mdeberta_06_multimodal.py" "${STAGE_DIR}/mdeberta_06_multimodal.py"
cp -- "${PROJECT_DIR}/requirements_mdeberta.txt" "${STAGE_DIR}/requirements.txt"
cp -a -- "${BASE_MODEL_DIR}" "${STAGE_DIR}/model/base"
cp -a -- "${HEAD_DIR}" "${STAGE_DIR}/model/head"

"${PYTHON}" - "${STAGE_DIR}/model/provenance.json" <<'PY'
import json
import pathlib
import sys

pathlib.Path(sys.argv[1]).write_text(
    json.dumps(
        {
            "experiment": "28_honest_fixed_sim_e3_cached_head",
            "encoder_fixed_holdout_macro_f1": 0.710271,
            "final_eval_encoder_macro_f1": 0.708091,
            "final_eval_encoder_head_macro_f1": 0.729544,
            "training_data": "competition train.jsonl and train_labels.csv only",
            "pretrained_encoder": "microsoft/mdeberta-v3-base",
            "offline": True,
        },
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)
PY

if [[ "${SMOKE_TEST}" == "1" ]]; then
    mkdir -p "${STAGE_DIR}/data"
    cp -- "${PROJECT_DIR}/data/test.jsonl" "${STAGE_DIR}/data/test.jsonl"
    cp -- "${PROJECT_DIR}/data/sample_submission.csv" "${STAGE_DIR}/data/sample_submission.csv"
    (
        cd -- "${STAGE_DIR}"
        TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 "${PYTHON}" script.py
    )
    test -s "${STAGE_DIR}/output/submission.csv"
    "${PYTHON}" - "${STAGE_DIR}/output/submission.csv" <<'PY'
import csv
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
with path.open(newline="", encoding="utf-8") as file:
    reader = csv.DictReader(file)
    rows = list(reader)
if reader.fieldnames != ["id", "action"] or len(rows) != 5:
    raise SystemExit(f"Smoke submission is invalid: columns={reader.fieldnames} rows={len(rows)}")
print(f"smoke_test=PASS rows={len(rows)}")
PY
    rm -rf -- "${STAGE_DIR}/data" "${STAGE_DIR}/output"
fi

mkdir -p "$(dirname -- "${ZIP_PATH}")"
(
    cd -- "${STAGE_DIR}"
    "${PYTHON}" - "${ZIP_PATH}" <<'PY'
import pathlib
import sys
import zipfile

target = pathlib.Path(sys.argv[1])
with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
    for path in sorted(pathlib.Path(".").rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts:
            archive.write(path, path.as_posix())
PY
)

ZIP_BYTES="$(stat -c %s "${ZIP_PATH}")"
if (( ZIP_BYTES >= ZIP_LIMIT_BYTES )); then
    echo "ZIP exceeds byte limit: ${ZIP_BYTES} >= ${ZIP_LIMIT_BYTES}" >&2
    rm -f -- "${ZIP_PATH}"
    exit 1
fi
echo "Created offline experiment-28 ZIP: ${ZIP_PATH}"
du -h "${ZIP_PATH}"
echo "zip_bytes=${ZIP_BYTES} limit_bytes=${ZIP_LIMIT_BYTES}"

