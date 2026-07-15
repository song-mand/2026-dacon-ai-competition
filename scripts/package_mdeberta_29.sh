#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd -- "${SCRIPT_DIR}/.." && pwd)}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv_mdeberta_py311}"
PYTHON="${VENV_DIR}/bin/python"
MODEL_DIR="${MODEL_DIR_29:-${PROJECT_DIR}/artifacts/mdeberta_29_label_graph_full}"
ZIP_PATH="${ZIP_PATH:-${PROJECT_DIR}/submissions/mdeberta_29_$(date +%Y%m%d_%H%M%S).zip}"
ZIP_LIMIT_BYTES="${ZIP_LIMIT_BYTES_29:-1000000000}"
SMOKE_TEST="${SMOKE_TEST:-1}"

for required in \
    "${PROJECT_DIR}/src/mdeberta_29_submission_runner.py" \
    "${PROJECT_DIR}/src/mdeberta_29_label_graph.py" \
    "${PROJECT_DIR}/src/mdeberta_06_multimodal.py" \
    "${PROJECT_DIR}/requirements_mdeberta.txt" \
    "${MODEL_DIR}/model.safetensors" \
    "${MODEL_DIR}/label_graph_config.json" \
    "${MODEL_DIR}/encoder_config/config.json" \
    "${MODEL_DIR}/tokenizer/tokenizer.json"; do
    if [[ ! -s "${required}" ]]; then echo "Required file is missing or empty: ${required}" >&2; exit 1; fi
done
if [[ -e "${ZIP_PATH}" ]]; then echo "Refusing to overwrite: ${ZIP_PATH}" >&2; exit 1; fi
"${PYTHON}" - "${MODEL_DIR}/label_graph_config.json" <<'PY'
import json, pathlib, sys
config = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
metrics = config.get("metrics", {})
if not metrics.get("trained_on_full", False) or not metrics.get("approved", False):
    raise SystemExit("Only an approved train-full experiment-29 artifact may be packaged")
print("package_quality_gate=PASS")
PY

STAGE_DIR="$(mktemp -d "${PROJECT_DIR}/.mdeberta29.XXXXXX")"
cleanup() {
    if [[ -n "${STAGE_DIR:-}" && "${STAGE_DIR}" == "${PROJECT_DIR}"/.mdeberta29.* ]]; then rm -rf -- "${STAGE_DIR}"; fi
}
trap cleanup EXIT
mkdir -p "${STAGE_DIR}/model"
cp -- "${PROJECT_DIR}/src/mdeberta_29_submission_runner.py" "${STAGE_DIR}/script.py"
cp -- "${PROJECT_DIR}/src/mdeberta_29_label_graph.py" "${STAGE_DIR}/mdeberta_29_label_graph.py"
cp -- "${PROJECT_DIR}/src/mdeberta_06_multimodal.py" "${STAGE_DIR}/mdeberta_06_multimodal.py"
cp -- "${PROJECT_DIR}/requirements_mdeberta.txt" "${STAGE_DIR}/requirements.txt"
cp -a -- "${MODEL_DIR}/." "${STAGE_DIR}/model/"

if [[ "${SMOKE_TEST}" == "1" ]]; then
    mkdir -p "${STAGE_DIR}/data"
    cp -- "${PROJECT_DIR}/data/test.jsonl" "${STAGE_DIR}/data/test.jsonl"
    cp -- "${PROJECT_DIR}/data/sample_submission.csv" "${STAGE_DIR}/data/sample_submission.csv"
    (cd -- "${STAGE_DIR}" && TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 "${PYTHON}" script.py)
    test -s "${STAGE_DIR}/output/submission.csv"
    rm -rf -- "${STAGE_DIR}/data" "${STAGE_DIR}/output"
fi

mkdir -p "$(dirname -- "${ZIP_PATH}")"
(cd -- "${STAGE_DIR}" && "${PYTHON}" - "${ZIP_PATH}" <<'PY'
import pathlib, sys, zipfile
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
echo "Created offline experiment-29 ZIP: ${ZIP_PATH}"
du -h "${ZIP_PATH}"
echo "zip_bytes=${ZIP_BYTES} limit_bytes=${ZIP_LIMIT_BYTES}"

