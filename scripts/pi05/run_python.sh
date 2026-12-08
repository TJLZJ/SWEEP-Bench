#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
unset PYTHONHASHSEED
project=$(cd "$(dirname "$0")/../.." && pwd)
export PYTHONPATH="$project:$project/scripts/pi05:$project/external/openpi/src:$project/external/openpi/packages/openpi-client/src${PYTHONPATH:+:$PYTHONPATH}"
export TMPDIR="$project/.tmp" WANDB_MODE=disabled PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${OMP_NUM_THREADS:-4}"
mkdir -p "$TMPDIR"
# An explicitly selected existing OpenPI runtime may be reused read-only.
exec "${PI05_PYTHON:-$project/.pi05-venv/bin/python}" "$@"
