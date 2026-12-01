#!/usr/bin/env bash
set -euo pipefail
source /etc/profile.d/clash.sh
cd "$HOME/Projects/SWEEP-Bench"
export TMPDIR="$PWD/.tmp" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export MS_ASSET_DIR="/shared/public/$(id -un)/SWEEP-Bench/assets/maniskill"
export XDG_CACHE_HOME="/shared/public/$(id -un)/SWEEP-Bench/assets/cache"
export HF_HUB_DISABLE_XET=1
.venv/bin/python scripts/cluster_assets.py
date -Is > install-logs/room-assets-complete.txt
