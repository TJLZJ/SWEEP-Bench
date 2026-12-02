#!/usr/bin/env bash
# Invoke in tmux only after the coordinator assigns idle GPUs.
set -euo pipefail
cd "$(dirname "$0")/../.."
steps=${1:?100 pilot, 200 resume, then 10000 after pilot gate}
gpu_pair=${2:?explicit assigned GPU index or pair required}
shift 2
mkdir -p .tmp
run_root=${PI05_RUN_ROOT:-/mnt/public/jzc/SWEEP-Bench/runs/v1}
mkdir -p "$run_root/.locks" /mnt/public/jzc/.locks
exec 7>"$run_root/.locks/ConveyorAxleSeat-v0-h10.lock"
flock -n 7 || { echo 'Run already has a trainer'; exit 1; }
IFS=, read -ra cards <<< "$gpu_pair"
test "${#cards[@]}" = 1 || { test "${#cards[@]}" = 2 && test "${cards[0]}" != "${cards[1]}"; }
for card in "${cards[@]}"; do
  [[ "$card" =~ ^[0-9]+$ ]]
  exec {gpu_lock}>"/mnt/public/jzc/.locks/pi05-gpu-$card.lock"
  flock -n "$gpu_lock" || { echo "GPU $card held by another trainer"; exit 1; }
  used=$(nvidia-smi -i "$card" --query-gpu=memory.used --format=csv,noheader,nounits)
  test "$used" -lt 512 || { echo "GPU $card occupied ($used MiB)"; exit 1; }
done
export CUDA_VISIBLE_DEVICES="$gpu_pair" XLA_PYTHON_CLIENT_MEM_FRACTION=0.90
export OPENPI_DATA_HOME=/mnt/public/jzc/.cache/openpi OMP_NUM_THREADS=8
export PI05_PYTHON=${PI05_PYTHON:-/root/Projects/ReflexBench/.pi05-venv/bin/python}
exec bash scripts/pi05/run_python.sh scripts/pi05/train.py \
 --task ConveyorAxleSeat-v0 --horizon 10 --steps "$steps" --batch-size 32 --fsdp-devices "${#cards[@]}" \
 --data /mnt/public/jzc/SWEEP-Bench/data/pi05-v1 \
 --base-params /mnt/public/jzc/.cache/openpi/openpi-assets/checkpoints/pi05_base/params \
 --output "$run_root" "$@"
