#!/usr/bin/env bash
#SBATCH --job-name=sweep-pi05-matrix
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --no-requeue
#SBATCH --output=/shared/public/%u/SWEEP-Bench/logs/%x-%A_%a.log
set -euo pipefail
cd "$HOME/Projects/SWEEP-Bench"
manifest=${1:?matrix JSON}
mapfile -t args < <(.venv/bin/python - "$manifest" "${SLURM_ARRAY_TASK_ID:?}" <<'PY'
import json,sys
x=json.load(open(sys.argv[1]))['cells'][int(sys.argv[2])]
for key in ('checkpoint','mode','execute','seed','episodes','speed','backgrounds'):print(x[key])
PY
)
test "${#args[@]}" = 7
exec bash scripts/pi05/evaluate.sbatch "${args[@]}"
