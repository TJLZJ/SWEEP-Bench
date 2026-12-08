#!/usr/bin/env bash
#SBATCH --job-name=sweep-pi05-matrix
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --no-requeue
#SBATCH --output=/shared/public/%u/SWEEP-Bench/logs/%x-%A_%a.log
set -euo pipefail
unset PYTHONHASHSEED
export PYTHONDONTWRITEBYTECODE=1
cd "$(dirname "$0")/../.."
sim_python="$HOME/Projects/SWEEP-Bench/.venv/bin/python"
export PYTHONPATH="$PWD:$PWD/scripts/pi05:$PWD/scripts/pi05/recovery_diagnostics"
manifest=${1:?matrix JSON};expected_digest=${2:?frozen manifest SHA256}
actual_digest=$(sha256sum "$manifest" | cut -d" " -f1)
test "$actual_digest" = "$expected_digest"
export SWEEP_EVAL_PROTOCOL_ID=$("$sim_python" -c 'import json,sys;print(json.load(open(sys.argv[1]))["protocol"]["protocol_id"])' "$manifest")
export SWEEP_CHECKPOINT_ID=$("$sim_python" -c 'import json,sys;print(json.load(open(sys.argv[1]))["checkpoint_id"])' "$manifest")
"$sim_python" -c 'import os,sys;sys.path.insert(0,"scripts/pi05");from protocol import identity;assert identity()["protocol_id"]==os.environ["SWEEP_EVAL_PROTOCOL_ID"]'
mapfile -t args < <("$sim_python" - "$manifest" "${SLURM_ARRAY_TASK_ID:?}" <<'PY'
import json,sys
x=json.load(open(sys.argv[1]))['cells'][int(sys.argv[2])]
for key in ('checkpoint','mode','execute','seed','episodes','speed','backgrounds'):print(x[key])
PY
)
test "${#args[@]}" = 7
exec bash scripts/pi05/evaluate.sbatch "${args[@]}"
