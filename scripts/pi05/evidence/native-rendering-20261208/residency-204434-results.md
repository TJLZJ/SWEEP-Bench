# Idle model residency did not reproduce the exact 38-action prefix

Diagnostic job **204434** completed with exit 0 on node5 in 3m16s. It is excluded
from all formal results and consumes no formal retry. Both arms reproduced the
same initial-state SHA, exact two-camera RGB, and all 38 fixed commands. Each
recorded 1,848 state phases with no nonfinite values; the formerly blocked step 38
returned from rendering in both arms.

| Diagnostic arm | GPU memory peak | Minimum host MemAvailable | Samples |
|---|---:|---:|---:|
| A: simulator, no model server | 1,918 MiB | 213.68 GiB | 12 |
| B: simulator plus warmed idle pi0.5 server | 10,533 MiB | 196.10 GiB | 74 |

Both used GPU `0c0777de-ac39-ee28-a4c5-46997301ddbb`, also observed in formal cell 84's
earlier stall. B's server PID 1680551 retained the same process start time and
8,606 MiB GPU residency before and after replay. Its predictions/resets/errors
stayed zero after the original synthetic sync/RTC warmup. GPU query samples were
available for both C and C+G processes; cgroup-v2 memory observations were saved.
The diagnostic was submitted only after formal active jobs fell to three. After
Slurm COMPLETED and queue disappearance, the audited slot restored formal throttle 4.

This supports only **non-reproduction under the instrumented conditions**. It
does not establish a repair, rule out driver failures or identify a unique cause.
Sampling can miss short peaks; extra state reads, synchronization/fsync and A→B
order alter timing. An idle server does not reproduce the full inference history.
See `residency-204434-summary.json` for source artifact hashes and measured values.

## What cross-episode history actually exists

The frozen `evaluate_isolated.py` creates a new simulator subprocess for **every
episode**, with `--episodes 1`, and cleans that process group before moving on.
The model server persists for the cell. Thus the missing history is the persistent
policy server's requests/allocator state and GPU-driver history across many
independent simulator lifecycles; it is not repeated scene resets inside one
persistent simulator process.

Read-only artifact checks confirmed cell 32’s preceding 22 episodes had 22 distinct
simulator PIDs, 5,163 logged actions and 1,726 requests; cell 21’s preceding 36 episodes
had 36 distinct PIDs, 9,500 actions and 967 requests. Their action commands, seeds,
initial-state records and initial RGB references allow a sequential action replay.

The saved traces **cannot reconstruct the original exact model inputs**. Noninitial
RGB/wrist frames and proprioception are not saved; subsequent image hashes are
null. Videos contain only the fixed camera and are lossy. A future history probe
could regenerate observations while replaying fixed commands, but could not prove
they match the original model inputs byte for byte or recreate exact wall timing
and allocator state. No data are synthesized to fill these gaps. No further GPU
probe is scheduled; a second formal-attempt failure would justify revisiting a
targeted history reproduction separately.

Detailed preserved evidence:
`recovery-v1/diagnostic-residency-ab/204434/` and
`recovery-v1/historical-replay-feasibility.json` under the formal root
`33a4a5a33a5da343`.
