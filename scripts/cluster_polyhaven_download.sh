#!/usr/bin/env bash
set -euo pipefail
source /etc/profile.d/clash.sh
cd "$HOME/Projects/SWEEP-Bench"
export TMPDIR="$PWD/.tmp" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export MS_ASSET_DIR="/shared/public/$(id -un)/SWEEP-Bench/assets/maniskill"
export XDG_CACHE_HOME="/shared/public/$(id -un)/SWEEP-Bench/assets/cache"
export SWEEP_ASSET_MAINTENANCE=1
.venv/bin/python scripts/cluster_polyhaven.py --prefetch
date -Is > install-logs/polyhaven-prefetch-complete.txt
