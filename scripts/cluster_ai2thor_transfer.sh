#!/usr/bin/env bash
# Read-only use of the already installed official legacy HF parallel backend.
set -euo pipefail
# The default multi-outlet proxy is inherited from the dev login shell.
# Personal proxy + Python TLS failed before the transfer; anonymous mirror works.
cd "$HOME/Projects/SWEEP-Bench"
export TMPDIR="$PWD/.tmp" PYTHONUNBUFFERED=1 TOKIO_WORKER_THREADS=4
export HF_HUB_ENABLE_HF_TRANSFER=1 HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export HF_ENDPOINT=https://hf-mirror.com
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
"$HOME/Projects/ReflexBench/.act-venv/bin/python" - <<'PY'
import time
from huggingface_hub import hf_hub_download
start = time.monotonic()
path = hf_hub_download("haosulab/AI2THOR", "ai2thor.zip", repo_type="dataset",
                       revision="1a173d5de042aaad8f1af09d4d2bc2ce4004b28a")
print({"path": path, "seconds": time.monotonic()-start}, flush=True)
PY
export MS_ASSET_DIR="/shared/public/$(id -un)/SWEEP-Bench/assets/maniskill"
export XDG_CACHE_HOME="/shared/public/$(id -un)/SWEEP-Bench/assets/cache"
.venv/bin/python scripts/cluster_assets.py --asset AI2THOR
date -Is > install-logs/room-assets-complete.txt
