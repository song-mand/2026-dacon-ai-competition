#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_DIR="${PROJECT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
VENV_DIR="${VENV_DIR_17:-${PROJECT_DIR}/.venv_qwen_teacher17_py311}"
PYTHON="${VENV_DIR}/bin/python"
BASE_DIR="${QWEN_TEACHER_BASE_DIR_17:-${PROJECT_DIR}/artifacts/pretrained/qwen3-8b-awq}"
MIN_FREE_GB="${MIN_FREE_GB_17:-15}"

if [[ ! -x "${PYTHON}" ]]; then
    echo "Missing environment: ${VENV_DIR}" >&2
    echo "Run: bash scripts/setup_qwen_teacher_17.sh" >&2
    exit 1
fi
mkdir -p "${BASE_DIR}"

available_bytes="$(df --output=avail -B1 "${BASE_DIR}" | tail -n 1 | tr -d ' ')"
required_bytes="$((MIN_FREE_GB * 1024 * 1024 * 1024))"
if (( available_bytes < required_bytes )); then
    echo "At least ${MIN_FREE_GB} GiB free is required on the target filesystem." >&2
    df -h "${BASE_DIR}" >&2
    exit 1
fi

echo "Downloading Qwen/Qwen3-8B-AWQ to: ${BASE_DIR}"
echo "HTTP fallback=${HF_HUB_DISABLE_XET:-1}; required_free_gb=${MIN_FREE_GB}"
env -u TRANSFORMERS_OFFLINE -u HF_HUB_OFFLINE \
    HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}" \
    "${PYTHON}" - "${BASE_DIR}" <<'PY'
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

repo_id = "Qwen/Qwen3-8B-AWQ"
base_dir = Path(sys.argv[1])
info = HfApi().model_info(repo_id)
snapshot_download(
    repo_id=repo_id,
    revision=info.sha,
    local_dir=base_dir,
    token=os.environ.get("HF_TOKEN") or None,
    max_workers=4,
)
files = [
    {"name": path.name, "bytes": path.stat().st_size}
    for path in sorted(base_dir.glob("*"))
    if path.is_file()
]
manifest = {
    "repo_id": repo_id,
    "revision": info.sha,
    "downloaded_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "files": files,
    "total_file_bytes": sum(row["bytes"] for row in files),
    "license": "Apache-2.0",
}
(base_dir / "download_manifest.json").write_text(
    json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True),
    encoding="utf-8",
)
PY

for required in config.json tokenizer.json model-00001-of-00002.safetensors model-00002-of-00002.safetensors; do
    if [[ ! -s "${BASE_DIR}/${required}" ]]; then
        echo "Downloaded checkpoint is incomplete: ${BASE_DIR}/${required}" >&2
        exit 1
    fi
done
"${PYTHON}" - "${BASE_DIR}" <<'PY'
import json, sys
from pathlib import Path

base = Path(sys.argv[1])
config = json.loads((base / "config.json").read_text(encoding="utf-8"))
quant = config.get("quantization_config", {})
if quant.get("quant_method") != "awq" or quant.get("bits") != 4:
    raise SystemExit(f"Unexpected quantization config: {quant}")
print("checkpoint_quantization=AWQ-4bit", quant)
PY
du -sh "${BASE_DIR}"
df -h "${BASE_DIR}"
echo "Completed: local teacher checkpoint at ${BASE_DIR}"
