# V2 launch plan — awaiting reviewed launcher start

Root explicitly authorized one new standalone diagnostic after v2 review.
This does not add a formal attempt. All 212084/v1 paths remain preserved.

- Runner `4dc53cb69ed8b933456f0f64455bfc779cfa9ba11b76f3071081cd8b9f794adc`
- Manifest `a52a518657be10c7ddb23c672c1254d9607d9b73e2a9aabb8dc230c6ff6ab1a1`
- Independent review `891c563cefd5797506bc512a9a3e211cc2c8a081b5e94d9fab5893ea06ce6502`
- Single-shot launcher `1ee4753b8b3c6d06954b6335f59a0177ebc2af1da8e7ba7a6867924c2c3a444e`

The launcher checks SHA-bound SWEEP observer proof, own-user queue empty, exact
24 children of 211976 terminal, and exact 212084 terminal. It holds existing
formal/recovery/capacity locks through live validation and receipt. It submits
once with partition gpu, node5, 1 GPU, 8 CPU, 64 GB, 90 min, no-requeue.
Unknown submission response/timeout leaves an intent and never retries.

Use a new tmux session `sweep-subcall-33-v2`, running the existing venv Python
against `.tmp/subcall-runner-preparation-v2/launch_once.py`, with:

```text
--gate /shared/public/jianzhongchen/SWEEP-Bench/pi05/formal/33a4a5a33a5da343/recovery-v1/diagnostic-slot-after-batch2.json
--gate-sha dd7cdf0205c69b4e35f4be5c3629558329e667387fc8ac51638d44dcd3b3616e
```

New output root:
`/shared/public/jianzhongchen/SWEEP-Bench/pi05/formal/33a4a5a33a5da343/recovery-v1/diagnostic-subcall-211976_33-v2`.
The new intent/receipt live under `launch-v2`; worker outputs under `<job>/bare`
and `<job>/marked`. No v1 output or intent is reused.

Result coverage is 1 original request known and 5 unknown. A/B equality covers
59 actions/results/fixed_cam frames and both RGB views/proprio at six request
boundaries; it never verifies all original 59-step images/proprio. Any native
debugger intervention is inconclusive. Zero exit can only mean a completed
fixed-action diagnostic with limited original coverage, not a native fix.
