#!/usr/bin/env bash
#SBATCH --job-name=sweep-pi05-eval
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --no-requeue
#SBATCH --output=/shared/public/%u/SWEEP-Bench/logs/%x-%j.log
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
unset PYTHONHASHSEED
cd "$(dirname "$0")/../.."
case "${SWEEP_V2_STAGE:?}" in pilot|formal) ;; *) exit 2;; esac
sim_python="$HOME/Projects/SWEEP-Bench/.venv/bin/python"
export PYTHONPATH="$PWD:$PWD/scripts/pi05:$PWD/external/openpi/src:$PWD/external/openpi/packages/openpi-client/src:$PWD/scripts/pi05/recovery_diagnostics"
checkpoint=${1:?checkpoint};mode=${2:?mode};execute=${3:?E}
seed=${4:-10000};episodes=${5:-20};speed=${6:-0.25};backgrounds=${7:-table}
job_tag=${SLURM_JOB_ID:?}
if test -n "${SLURM_ARRAY_JOB_ID:-}"; then job_tag="${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID:?}"; fi
out="/shared/public/$(id -un)/SWEEP-Bench/pi05/cpu-readback-v2/$SWEEP_V2_STAGE/evaluations/$job_tag-$mode-e$execute-s$seed-v$speed"
mkdir -p "$(dirname "$out")" .tmp
mkdir "$out"
export TMPDIR="$PWD/.tmp" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export MS_ASSET_DIR="/shared/public/$(id -un)/SWEEP-Bench/assets/maniskill"
export XDG_CACHE_HOME="/shared/public/$(id -un)/SWEEP-Bench/assets/cache"
export TORCH_HOME="$HOME/.cache/torch"
export PI05_PYTHON=${PI05_PYTHON:-$HOME/Projects/ReflexBench/.pi05-venv/bin/python}
export OPENPI_DATA_HOME="/shared/public/$(id -un)/ReflexBench/pi05/openpi-cache"
export XLA_PYTHON_CLIENT_PREALLOCATE=false HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export NO_PROXY="127.0.0.1,localhost,${NO_PROXY:-}" no_proxy="127.0.0.1,localhost,${no_proxy:-}"
lock_root="/shared/public/$(id -un)/.locks/pi05-ports";mkdir -p "$lock_root"
base_port=$((20000 + ($(id -u) - 2001) * 50));port=''
for ((offset=3;offset<50;offset++)); do
  candidate=$((base_port+offset));exec 8>"$lock_root/$(hostname -s)-$candidate.lock"
  if flock -n 8; then port=$candidate;break;fi
done
test -n "$port"
bash scripts/pi05/run_python.sh scripts/pi05/policy_server.py --checkpoint "$checkpoint" --port "$port" --run-id "$job_tag" --ready-file "$out/server-ready.json" > "$out/server.log" 2>&1 &
server=$!
trap 'kill "$server" 2>/dev/null || true; wait "$server" 2>/dev/null || true' EXIT
ready=0
for ((i=0;i<900;i++)); do
  kill -0 "$server" || { tail -60 "$out/server.log"; exit 1; }
  if test -f "$out/server-ready.json" && curl --noproxy '*' --max-time 2 -fsS "http://127.0.0.1:$port/info" > "$out/policy-info.json" 2>/dev/null; then
    "$sim_python" -c 'import json,sys,pathlib; x=json.load(open(sys.argv[1])); assert x["run_id"]==sys.argv[2] and x["checkpoint"]==str(pathlib.Path(sys.argv[3]).resolve())' "$out/policy-info.json" "$job_tag" "$checkpoint"
    ready=1;break
  fi
  sleep 1
done
test "$ready" = 1
PYTHONPATH="$PWD:${PYTHONPATH:-}" "$sim_python" scripts/pi05/evaluate_isolated.py --server-url "http://127.0.0.1:$port" \
 --output "$out/episodes" --mode "$mode" --execute "$execute" --seed "$seed" --episodes "$episodes" --speed "$speed" --backgrounds "$backgrounds"
"$sim_python" scripts/pi05/summarize.py "$out/episodes/results.json" --expected-episodes "$episodes" --output "$out/summary.json"
