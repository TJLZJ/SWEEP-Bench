# V2 standalone subcall diagnostic: prepared, not executed

V1 job **212084** stopped after ten steps per arm because the diagnostic code
incorrectly indexed a normal null hash field. Its output/review/source remain
unchanged evidence; it was not a native fault reproduction. This v2 is unexecuted.

This is an independent diagnostic for **211976_33**, not a third formal attempt,
not a renderer fix, and not an extension of the formal recovery budget. No GPU
has been allocated for it. The frozen SWEEP repository and site-packages remain
unchanged. `runner.py` has no submission function; root must explicitly schedule
one standalone GPU after the current formal array ends.

## Fixed target and evidence

- Async, H=10, E=10, d=2, speed 0.125, seed **30028**, AI2THOR 9.
- Original worker: `.../evaluations/211976_33-async-e10-s30000-v0.125/episodes/workers/episode_0028`.
- Original GPU: `GPU-e8b84509-bb0f-2367-8366-a87eb1272f94`, node5.
- 58 recorded successful returns from `env.step`, no task success. Python stack
  then points at RenderCamera line 173, through `BaseEnv.step`, before action 59
  is logged. This establishes the render-readback boundary; it does not distinguish
  the native get-picture call from the `.torch()` conversion on that same line.
- Six recorded requests have ids 0–5 and observation steps 0,10,…,50. The original
  schedule produces ten actions per request: two hold actions, then raw chunk
  indices 2–9. Action 59 therefore comes from request 5, raw chunk index **8**.
  `reconstruct` checks original event order and timing, all 58 physical targets
  and controller actions, and derives only this one unreturned action. It uses
  the original SHA-bound schedule/action code, float32 conversion and clipping.
- Initial state JSON, both original initial PNGs, full raw trace, original formal
  contract and failure records are copied unchanged under `failure-211976_33`.
  `runner-manifest.json` binds their original remote paths and content hashes.
  The full source protocol, additional monitor helpers and relevant SDK Python
  files are also bound; a drifted source aborts before simulator import.

`prefix-derivation.json` records the exact action 59 and final manifest/code SHA.
The original 58 actions plus the reconstructed action are in the manifest.

## Two fresh-process arms on one allocated GPU

Run **bare**, then **marked**, sequentially. Each constructs the original task,
uses the existing Torch UUID → PCI → SAPIEN device check, resets to seed 30028,
and requires the entire initial state and decoded RGB pixels to equal the saved
reference before any replay action. The marked arm temporarily installs three
source/AST-bound Python clones; the bare arm validates the same targets without
assigning them. Both restore assignments and close the environment on exit.

The underlying capture and texture iteration are never reordered or sorted.
Both diagnostic processes use `PYTHONHASHSEED=0` for a shared new hash order;
the original worker's random hash seed/order was not recorded and cannot be
recovered. Actual marked camera/texture calls are recorded in execution order.
This is a deliberate diagnostic difference, not proof of the original ordering.

The original pre-request `images_from_obs`, `state_from_obs`, PNG encoding,
post-step scalar reads, post-step RGB extraction, frame retention, float32
controller construction and action CPU copy remain at their original positions.
No extra physics step, CUDA synchronization, image fallback or shader/material
change is introduced. Diagnostic digesting and marker I/O do add CPU time.

Original `/predict` RPCs are replaced by the exact saved raw-action schedule.
There is **no model process**, no original inference delay, no persistent policy
GPU pressure and no reconstruction of previous episode/policy input history.
The frozen policy server only records RGB hashes when observation_step==0.
Request 0 is known; requests 1–5 are null and remain **unknown**, never true,
false or empty maps. The output separates original coverage (1 known, 5 unknown)
from A/B comparisons. Any mismatch in known original hashes is inconclusive;
malformed nonnull hashes fail closed. Original noninitial proprio, terminal flags
and complete model input history were not saved.

Between A and B, the pair compares full initial state, every executed
action/result/post-step **fixed_cam** RGB hash, and both fixed_cam/wrist_cam RGB
and regenerated proprio at six request boundaries.
These comparisons are not comparisons to unavailable original proprio or
noninitial RGB. Each arm must actually finish exactly 59 actions; only the first
58 actions had returned in the original job. The 59th is reconstructed, not an
originally completed transition. Even if all comparisons pass,
completion means **not reproduced under this fixed-action diagnostic with
limited original coverage**, never “fixed.” `ab_equivalent` may be true while
`all_original_requests_verified` and
`full_original_trajectory_equivalence_verified` remain false. The existing successful 38-step and resident-idle A/B controls retain
that same limitation.

## Markers, lifetime, and native stacks

`probe.py` records Python subcall entry/exit/error for `take_picture`,
`get_picture_cuda`, `.torch()` and RGB `.cpu()`. Camera names and actual texture
arguments are primitive metadata. The original chained receiver expression
remains nested; CPU tests prove handle destruction after `.torch()` and before
indexing, and no added retained handles after exceptions or marker-write failure.
`PLAN.md` documents remaining global-snapshot and metadata-read ordering effects;
these CPU tests do not prove pybind lifetime or timing transparency on a GPU.

Unmatched `get_picture_cuda` entry cannot distinguish render timeline wait,
copy-fence wait or external-memory mapping. For a stalled arm after the initial
state/RGB gate, the supervisor may capture one native stack after 240 seconds
without **real step progress**. It never treats marker traffic as progress and
never attaches during the normal startup grace period.

Only the supervisor's own direct child, with matching PID/start ticks/UID/parent,
may be captured. A pidfd stops that exact child first; bounded GDB then reads
`thread apply all bt`, detaches, and the child is resumed in `finally`. GDB startup
files, auto-loading and debuginfod are disabled. The worker only permits its
parent and descendants via process-local `PR_SET_PTRACER`; denial is recorded,
not bypassed. No sudo, installation or debugger expression execution is used.
Cancellation/timeout kills and reaps the debugger and resumes the worker before
normal cleanup. Any attempted native capture is explicitly flagged as
`diagnostic_intervention`; even two successful process exits then yield
`intervention_inconclusive` and a nonzero overall exit, never a clean A/B pass. These are intrusive observations after a stall, not transparent
measurements of the unstalled runtime.

Startup grace: 1800 seconds. Post-gate progress timeout: 300 seconds. Each arm
wall limit: 2400 seconds. GDB limit: 20 seconds, plus at most 2 seconds to stop
and bounded process cleanup. Worker/PID registration cancellation and tree cleanup
are CPU-tested. Unkillable kernel/driver state cannot be guaranteed removable by
Python; Slurm remains the outer allocation/time boundary and any cleanup error
must stay visible rather than being reported as successful completion.

## Execution and review gates

CPU review is required before execution. `runner-review.json` must bind the exact
manifest and runner SHA. A future root-authorized Slurm job can invoke the existing
venv Python with `runner.py run --manifest <absolute manifest> --digest <SHA>
--review-sha <SHA>` from the isolated prepared folder. `run` and `worker` reject
non-Slurm contexts and arrays. Use one GPU, 8 CPUs, 64 GB, at most 90 minutes and
`--no-requeue`; do not submit until root explicitly schedules it after formal jobs.
This document is not a submission receipt.

Output is restricted to
`/shared/public/jianzhongchen/SWEEP-Bench/pi05/formal/33a4a5a33a5da343/recovery-v1/diagnostic-subcall-211976_33-v2/<job>`.
It never publishes formal results, routes, attempts or aggregate metrics. An
already-existing job output directory refuses reuse. A failure in either arm
stays visible; an uncancelled second arm may still run to collect its independent
control, but the pair cannot pass if either arm failed, A/B diverged or a known original hash mismatched.
Unknown original hashes remain separately unknown and do not become matched. Review PASS here means diagnostic preparation only, not GPU authorization.

## Evidence status and next decision

Linux CPU tests run with `CUDA_VISIBLE_DEVICES=` and no Torch/SAPIEN imports in
the test process. Tests cover prefix/seed/schedule/action drift, state/RGB gating,
all-clones-before-install and exception restoration, exclusive output, native
identity rejection, STOP/cancel/CONT, bounded debugger cleanup, PID registration
cancellation, real CPU child stall cleanup and temporary-object destruction.
The initial missing-runner test failure is capability evidence only; no dependable
native red replay has been established.

A later second failure at `211976_32` is a separate possible target: seed 30022,
step 59→60, not the old step 37→38. It is not included in this run. The second
DeviceLost at `211976_73` occurred in **ReplicaCAD 44**, seed 10045, step 71→72.
Therefore AI2THOR is not a necessary condition; earlier first-attempt AI2THOR-only
correlation cannot exclude a shared renderer/interop failure.

If both 59-step arms pass, a next proposal could compare multiple fresh-process
repetitions of the same scene, or instrument a real-policy diagnostic. Neither
option is prepared as an automatic loop or authorized by this document.


## Runtime assumption audit after 212084

`nullable-red.log` exercises the actual trace's six request boundaries through
the 59-action reconstructed schedule and hits the exact old NoneType indexing
error. `test_nullable_requests.py` then tests the corrected request comparison,
coverage and invalid nonnull digests; these are the same functions called by
the real worker. All six raw chunks are finite 10×8 arrays. The first 58 action
records have success=false and no original done/proprio field. The collector
requires 59 returned diagnostic actions and labels the last as reconstructed
from an originally unreturned action. `cpu-green.log` records 31 Linux tests
with CUDA devices hidden and temporary files confined to the project folder.

212084 both passed exact original initial state/RGB and their first ten action,
result and post-step RGB records were byte-identical. The marked arm observed
capture order head, side+Y, side−Y, wrist, hand. The first four used Position→Color;
hand used Color→PositionSegmentation. This is actual observed diagnostic ordering
under hash seed 0, not proof of the old failure's unrecorded hash order. The
non-policy hand camera must not be removed: it is part of the unchanged native
sensor pipeline. All v1 capture texture fields are null as intended. No native
stack, watchdog or DeviceLost occurred in those ten steps.


`test_worker_path.py` also executes the **actual worker function body** using
CPU substitutes for simulator/Torch dependencies and the real initial PNGs/trace.
It does not rewrite the production loop. It checks 59 env.step calls, six request
boundaries, state/image/PNG read positions, known/unknown output, A/B collector
round-trip, and zero actions when the initial RGB gate fails. The same test
against the untouched v1 runner SHA50529e8a reproduces the real TypeError at
worker line285 without importing Torch or SAPIEN (`worker-path-v1-red.log`).
V2 passes. This validates the harness fix; it is not a reproduction of the
native GPU hang.
