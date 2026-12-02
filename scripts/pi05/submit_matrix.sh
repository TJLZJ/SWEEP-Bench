#!/usr/bin/env bash
# Run inside tmux on the dev host. This is never launched automatically.
set -euo pipefail
cd "$(dirname "$0")/../.."
manifest=${1:?matrix JSON};concurrency=${2:-1}
test -n "${TMUX:-}" || { echo 'Start this submit/monitor command inside tmux';exit 1; }
read -r stage count < <(.venv/bin/python -c 'import json,sys; x=json.load(open(sys.argv[1])); print(x["stage"],len(x["cells"]))' "$manifest")
if test "$stage" = formal; then
  gate=${3:?paired six-cell pilot summary required}
  .venv/bin/python - "$gate" "$manifest" <<'PY'
import json,sys
x=json.load(open(sys.argv[1]));matrix=json.load(open(sys.argv[2]))
assert x['paired_initial_states_verified'] and x['stage']=='pilot'
assert x['protocol_id']==matrix['protocol']['protocol_id']
assert len(x['artifact_checks'])==6
assert {(c['mode'],c['execute']) for c in x['cells']}=={(m,e) for m in ('sync','async','rtc') for e in (3,10)}
assert all(c['n']==20 and c['background_scope']=='official_table_subset' for c in x['cells'])
PY
fi
mkdir -p "/shared/public/$(id -un)/SWEEP-Bench/logs"
snapshot_root="/shared/public/$(id -un)/SWEEP-Bench/pi05/manifests";mkdir -p "$snapshot_root"
digest=$(sha256sum "$manifest" | cut -d" " -f1)
snapshot="$snapshot_root/$digest.json"
if ! test -f "$snapshot";then cp "$manifest" "$snapshot";chmod 444 "$snapshot";fi
test "$(sha256sum "$snapshot" | cut -d" " -f1)" = "$digest"
# --wait keeps the tmux controller alive until every scheduled cell terminates.
sbatch --wait --array="0-$((count-1))%$concurrency" scripts/pi05/evaluate_matrix.sbatch "$snapshot" "$digest"
