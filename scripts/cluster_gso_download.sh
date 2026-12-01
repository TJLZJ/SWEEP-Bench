#!/usr/bin/env bash
# Download/extract only on dev; geometry processing and simulation stay in Slurm.
set -euo pipefail
source /etc/profile.d/clash.sh
cd "$HOME/Projects/SWEEP-Bench"
export TMPDIR="$PWD/.tmp" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export MS_ASSET_DIR="/shared/public/$(id -un)/SWEEP-Bench/assets/maniskill"
export XDG_CACHE_HOME="/shared/public/$(id -un)/SWEEP-Bench/assets/cache"
export SWEEP_ASSET_MAINTENANCE=1
rm -f install-logs/gso-prefetch-complete.txt
for attempt in 1 2 3 4 5; do
  .venv/bin/python scripts/cluster_gso_prefetch.py
  if .venv/bin/python -c 'import json,os;from pathlib import Path;a=json.loads((Path(os.environ["XDG_CACHE_HOME"])/"sweep_bench/gso/cluster-gso-prefetch.json").read_text());assert a["successful"]==a["total"]'; then
    break
  fi
done
.venv/bin/python -c 'import json,os;from pathlib import Path;a=json.loads((Path(os.environ["XDG_CACHE_HOME"])/"sweep_bench/gso/cluster-gso-prefetch.json").read_text());assert a["successful"]==a["total"]'
date -Is > install-logs/gso-prefetch-complete.txt
