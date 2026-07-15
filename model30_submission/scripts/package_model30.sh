#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd -- "${SCRIPT_DIR}/.." && pwd)}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv_mdeberta_py311}"
PYTHON="${PYTHON:-${VENV_DIR}/bin/python}"
MODEL_DIR="${MODEL_DIR_30:-${PROJECT_DIR}/artifacts/model30_field_aware_full}"
ZIP_PATH="${ZIP_PATH:-${PROJECT_DIR}/submissions/model30_$(date +%Y%m%d_%H%M%S).zip}"
SMOKE_TEST="${SMOKE_TEST:-1}"
ZIP_LIMIT_BYTES="${ZIP_LIMIT_BYTES:-1000000000}"

for file in \
  "${PROJECT_DIR}/src/model30_submission_runner.py" \
  "${PROJECT_DIR}/src/model30_field_aware.py" \
  "${PROJECT_DIR}/src/mdeberta_06_multimodal.py" \
  "${PROJECT_DIR}/src/mdeberta_11_cached_reuse.py" \
  "${MODEL_DIR}/model.safetensors" \
  "${MODEL_DIR}/model30_config.json" \
  "${MODEL_DIR}/encoder_config/config.json" \
  "${MODEL_DIR}/tokenizer/tokenizer.json"; do
  [[ -s "${file}" ]] || { echo "Missing required file: ${file}" >&2; exit 1; }
done
[[ -x "${PYTHON}" ]] || { echo "Python environment not found: ${PYTHON}" >&2; exit 1; }
mkdir -p "$(dirname -- "${ZIP_PATH}")"
[[ ! -e "${ZIP_PATH}" ]] || { echo "Refusing to overwrite: ${ZIP_PATH}" >&2; exit 1; }

"${PYTHON}" - "${MODEL_DIR}/model30_config.json" <<'PY'
import json
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
config = json.loads(path.read_text(encoding="utf-8"))
metrics = config.get("metrics", {})
if not metrics.get("trained_on_full", False):
    raise SystemExit("Refusing to package a validation-only model30 artifact")
reference = metrics.get("validation_reference", {})
print(
    "package_quality_check=PASS "
    f"validation_macro_f1={reference.get('calibrated_macro_f1', 'unknown')} "
    f"validation_gain={reference.get('gain', 'unknown')}"
)
PY

STAGE="$(mktemp -d "${PROJECT_DIR}/.model30.XXXXXX")"
trap 'rm -rf -- "${STAGE}"' EXIT
mkdir -p "${STAGE}/model"
cp "${PROJECT_DIR}/src/model30_submission_runner.py" "${STAGE}/script.py"
cp "${PROJECT_DIR}/src/model30_field_aware.py" "${STAGE}/model30_field_aware.py"
cp "${PROJECT_DIR}/src/mdeberta_06_multimodal.py" "${STAGE}/mdeberta_06_multimodal.py"
cp "${PROJECT_DIR}/src/mdeberta_11_cached_reuse.py" "${STAGE}/mdeberta_11_cached_reuse.py"
cp -a "${MODEL_DIR}/." "${STAGE}/model/"
cat > "${STAGE}/requirements.txt" <<'REQ'
# The evaluation server already provides the required versions of torch,
# transformers, numpy, scikit-learn, sentencepiece and their dependencies.
# An empty requirements file avoids unnecessary installation and conflicts.
REQ

if [[ "${SMOKE_TEST}" == "1" ]]; then
  for file in "${PROJECT_DIR}/data/test.jsonl" "${PROJECT_DIR}/data/sample_submission.csv"; do
    [[ -s "${file}" ]] || { echo "Smoke-test file missing: ${file}" >&2; exit 1; }
  done
  mkdir -p "${STAGE}/data"
  cp "${PROJECT_DIR}/data/test.jsonl" "${STAGE}/data/test.jsonl"
  cp "${PROJECT_DIR}/data/sample_submission.csv" "${STAGE}/data/sample_submission.csv"
  (cd "${STAGE}" && MODEL30_BATCH_SIZE=8 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 "${PYTHON}" script.py)
  [[ -s "${STAGE}/output/submission.csv" ]] || { echo "Smoke inference did not create submission.csv" >&2; exit 1; }
  rm -rf "${STAGE}/data" "${STAGE}/output"
fi

(cd "${STAGE}" && "${PYTHON}" - "${ZIP_PATH}" <<'PY'
import pathlib
import sys
import zipfile

out = pathlib.Path(sys.argv[1])
with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
    for path in sorted(pathlib.Path(".").rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts:
            archive.write(path, path.as_posix())
with zipfile.ZipFile(out) as archive:
    bad = archive.testzip()
    if bad:
        raise SystemExit(f"Corrupt ZIP member: {bad}")
    names = set(archive.namelist())
    for required in ("script.py", "requirements.txt", "model/model.safetensors", "model/model30_config.json"):
        if required not in names:
            raise SystemExit(f"Missing ZIP member: {required}")
PY
)
bytes="$(stat -c %s "${ZIP_PATH}")"
if (( bytes >= ZIP_LIMIT_BYTES )); then
  rm -f "${ZIP_PATH}"
  echo "ZIP size limit exceeded: ${bytes} >= ${ZIP_LIMIT_BYTES}" >&2
  exit 1
fi
echo "Created: ${ZIP_PATH}"
echo "zip_bytes=${bytes}"
du -h "${ZIP_PATH}"
