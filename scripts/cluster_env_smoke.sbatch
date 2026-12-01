#!/usr/bin/env bash
#SBATCH --job-name=sweep-env-smoke
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=/shared/public/%u/SWEEP-Bench/logs/%x-%j.log
set -euo pipefail
cd "$HOME/Projects/SWEEP-Bench"
export TMPDIR="$PWD/.tmp"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export MS_ASSET_DIR="/shared/public/$(id -un)/SWEEP-Bench/assets/maniskill"
export XDG_CACHE_HOME="/shared/public/$(id -un)/SWEEP-Bench/assets/cache"
export TORCH_HOME="$HOME/.cache/torch"
unset SWEEP_ASSET_MAINTENANCE SWEEP_ALLOW_PARTIAL_OBJECT_CACHE
exec .venv/bin/python scripts/cluster_env_smoke.py "$@"
