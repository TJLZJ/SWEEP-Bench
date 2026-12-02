#!/usr/bin/env bash
# Run inside tmux on the dev host. This is never launched automatically.
set -euo pipefail
cd "$(dirname "$0")/../.."
manifest=${1:?matrix JSON};concurrency=${2:-1}
test -n "${TMUX:-}" || { echo 'Start this submit/monitor command inside tmux';exit 1; }
read -r stage count < <(.venv/bin/python -c 'import json,sys; x=json.load(open(sys.argv[1])); print(x["stage"],len(x["cells"]))' "$manifest")
if test "$stage" = formal; then
  gate=${3:?paired six-cell pilot summary required}
  .venv/bin/python - "$gate" <<'PY'
import json,sys
x=json.load(open(sys.argv[1]));assert x['paired_initial_states_verified']
assert {(c['mode'],c['execute']) for c in x['cells']}=={(m,e) for m in ('sync','async','rtc') for e in (3,10)}
assert all(c['n']==20 and c['background_scope']=='official_table_subset' for c in x['cells'])
PY
fi
mkdir -p "/shared/public/$(id -un)/SWEEP-Bench/logs"
# --wait keeps the tmux controller alive until every scheduled cell terminates.
sbatch --wait --array="0-$((count-1))%$concurrency" scripts/pi05/evaluate_matrix.sbatch "$manifest"
