#!/usr/bin/env bash
#SBATCH --job-name=sweep-assets
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --no-requeue
#SBATCH --output=/shared/public/%u/SWEEP-Bench/logs/%x-%j.log
set -euo pipefail
cd "$HOME/Projects/SWEEP-Bench"
export TMPDIR="$PWD/.tmp"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
export MS_ASSET_DIR="/shared/public/$(id -un)/SWEEP-Bench/assets/maniskill"
export XDG_CACHE_HOME="/shared/public/$(id -un)/SWEEP-Bench/assets/cache"
export TORCH_HOME="$HOME/.cache/torch"
export SWEEP_ASSET_MAINTENANCE=1
export HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_IMPLICIT_TOKEN=1
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HF_HUB_OFFLINE HF_DATASETS_OFFLINE
if [[ "${1:-all}" == local ]]; then
  # Independent source prefixes can be imported while GSO/Poly Haven transfer.
  .venv/bin/python scripts/import_objects.py --source ycb --limit 100 --merge
  .venv/bin/python scripts/import_robocasa.py --merge
  exit
fi
if [[ "${1:-all}" == polyhaven ]]; then
  .venv/bin/python scripts/cluster_polyhaven.py --merge
  exit
fi
# Geometry processing is independent of the remaining AI2THOR room download.
# GSO transfer runs on dev with the user's fast personal proxy (download only).
# Compute-node default proxy is ~10 KB/s to Fuel; do not inherit localhost proxy.
while [[ ! -f install-logs/gso-prefetch-complete.txt ]]; do sleep 30; done
.venv/bin/python scripts/cluster_import_gso.py --source gso --limit 1100 --merge
.venv/bin/python scripts/import_objects.py --source ycb --limit 100 --merge
.venv/bin/python scripts/cluster_polyhaven.py --merge
.venv/bin/python scripts/import_robocasa.py --merge
.venv/bin/python scripts/split_merged_sets.py --apply
.venv/bin/python scripts/reclassify_roles.py --apply
.venv/bin/python scripts/rehull_collisions.py --ids-file data/rehull_convex_hull_ids.txt --apply
.venv/bin/python scripts/merge_mesh_manifests.py --check-only
