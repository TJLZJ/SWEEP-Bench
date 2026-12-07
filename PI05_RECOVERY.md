# Formal evaluation recovery (2026-12-07)

The frozen run is `/shared/public/jianzhongchen/SWEEP-Bench/pi05/formal/33a4a5a33a5da343`.
Training finished at step 10000; the selected checkpoint is step 8000. Recovery
does not train, change that checkpoint, or change the evaluation protocol.

## Observed failure and uncertainty

`169457_0` and fourteen cells in array `169476` completed. Their 750 episodes are
retained byte for byte. `169476_1` timed out after four hours; the old dispatcher
then cancelled the remaining array. Four incomplete cells contain another 135
episodes. Those partial directories remain available as diagnostic evidence but
are excluded from the final evaluation population.

In `169476_1`, seed 10035 finished and seed 10036 emitted material-loading
warnings. No initial-state or action record for seed 10036 followed. The sampled
GPU memory did not grow to the allocation limit. This localizes the stall before
the first recorded action but does not establish a driver or simulator root cause.
The old `evaluate_isolated.run_worker` had no progress timeout, so a stuck child
left its parent waiting until Slurm's wall-time limit. A CPU fixture with that
actual function and a stopped child reproduced the unbounded wait.

Candidate causes, in priority order: native scene/reset loading; a transient
device wait; an RPC or subprocess wait. A fresh one-episode run of seed 10036,
Sync E10, speed 0.1, official background pool, is diagnostic only. Its output is
never inserted into the formal matrix. A single successful rerun cannot prove the
original native stall's cause.

## Recovery boundary

Only new orchestration modules are added. All source files covered by the frozen
protocol and original orchestration snapshot remain unchanged. The new code is
SHA256-bound separately in `recovery-v1/code.json` and `plan.json`.

`recovery_monitor.py` wraps the existing evaluation shell entrypoint. The watchdog
observes artifact size changes and completed-episode advancement, not log output,
resource samples, or file mtimes. Loading gets 1800 seconds (the existing server
readiness loop permits 900); an episode that has started writing trace gets 300
seconds without progress (the existing HTTP timeout is 180). Neither threshold
changes an episode's simulated-time horizon or success condition.

On a stall it records `/proc` wait channels and available kernel stacks, signals
only Python processes that registered a diagnostic handler, then terminates the
observed descendant tree, including nested process sessions. PID start times
protect against recycled PIDs. Slurm retains the job's final process containment.
The opt-in `recovery_diagnostics/sitecustomize.py` imports only standard-library
diagnostic/file/signal modules. It imports no numerical, RNG, simulator or policy
module and writes no data into the frozen evaluation artifacts. Its identity is
recorded alongside each attempt.

`recover_formal.py prepare` validates and SHA256-hashes the 154 formal artifacts
in each of the fifteen completed cells: result/statistics/trace/initial state,
50 videos and 100 initial images. It freezes their routes and the other 219 cell
indices. Existing partial results are never merged into a new cell.

`recover_formal.py dispatch` runs in remote tmux and submits Slurm arrays with
one whole GPU, eight CPUs, 64 GiB, four hours, `--no-requeue`, concurrency four.
Each missing cell gets at most **two new attempts total**: an initial recovery
attempt and at most one infrastructure retry. Every attempt writes a fresh
Slurm-ID output directory. A low or zero success rate never triggers a retry.
Only watchdog exit 75 with its matching audit record, TIMEOUT, NODE_FAIL,
BOOT_FAIL or PREEMPTED are retryable. Other failures stop the dispatcher.
Dispatcher signals pause only the observer; submitted Slurm work continues,
and restarting follows its existing receipts. Unavailable Slurm accounting keeps
the observer alive in `waiting_accounting`, retrying reads after 30, 60, then at
most 120 seconds. Unknown accounting never causes another submission.
Non-retryable cell failures or exhausted retries require attention while other
running cells retain their allocations and outputs. The dispatcher never
automatically cancels an entire array. A worker receiving Slurm cancellation
still diagnoses/cleans its own descendant tree.

Submission intent is fsynced before `sbatch`; the returned job ID is separately
fsynced. An intent without a receipt is ambiguous and stops for reconciliation,
never blind resubmission. Accepted routes are persisted individually. The final
aggregate rechecks all retained artifact hashes and the existing strict 234-cell,
11700-episode matrix, including all six conditions and every pairwise initial
state/image comparison. Old failure records are retained; recovery has separate
state, attempts, summary and completion files.

## CPU regression

From `~/Projects/SWEEP-Bench` on 4090-40ka:

```sh
PYTHONPATH=scripts/pi05:scripts/pi05/tests .venv/bin/python -m unittest scripts/pi05/tests/test_recovery.py -v
```

This exercises the actual `run_worker` wait through the outer watchdog with
nested `setsid` workers ignoring TERM, verifies stack capture and cleanup,
cancellation during launch, immediate exit, loading grace, real progress versus
log noise/touch, diagnostic import isolation, durable submission receipts and
the dispatcher's two-attempt bound. Temporary fixtures live under the project's
`.tmp/recovery-tests`, never `/tmp`.

## Explicit native infrastructure incident

The first recovery array's `194482_21` failed on node2 with a terminal
`RuntimeError: vk::Device::waitForFences: ErrorDeviceLost` in SAPIEN's
`get_picture_cuda`, called by ManiSkill's camera observation during `env.step`.
The last completed step for seed 10036 was 103 (5.15 simulated seconds); the
attempt to return observation for step 104 failed. The allocated GPU was
`GPU-9a17672c-2930-2114-4922-a8be782571ad`. Sampled GPU peak was 10909/49140 MiB
and sampled process RSS peak was 15641202688 bytes. These samples do not identify
the driver failure's cause, but the traceback establishes a native rendering
infrastructure failure rather than a task's ordinary unsuccessful outcome.

The frozen dispatcher correctly stopped for this previously unclassified exit 1
and left the other array cells running. `recovery_incident.py` provides a separate,
explicit recovery entrypoint; none of the three code files already bound to
queued Slurm tasks is changed. Its `record` command accepts only an incomplete
first recovery attempt with the exact native rendering traceback and Slurm exit.
It preserves byte-exact copies of the stop/state records and hashes eleven
evidence files. `dispatch` revalidates that inventory and signature, archives the
stop evidence before clearing only its matching active flag, and extends the old
retry predicate for the exact adjudicated job/index/status/exit tuple.

The existing second whole-cell attempt is used after the first array finishes;
no new retry budget, seed, threshold or score-based selection is introduced.
Only explicitly supplied incident records are accepted; further exceptions still
stop for investigation. On restart, supply all previously adjudicated incident
paths. A different second-attempt job ID is not covered by an old adjudication,
so repeated DeviceLost cannot trigger an unlimited retry. The original 36 partial
episodes and rendering log remain unchanged in their failed directory.

## Audited scheduling exclusion

The same allocated GPU on node2 later stalled at SAPIEN camera observation in
`194482_33`, seed 30022, after step 61. The watchdog captured the rendering
stack, terminated the descendant tree, and returned the existing retryable exit
75. A separate CPU-only Slurm probe verified that all recorded processes had
exited. GPU health and kernel Xid status could not be established: the CPU-only
job had no NVML-visible GPUs and lacked system journal permission.

`194482_32` also returned watchdog exit 75 at native camera observation, on
node3's different GPU `GPU-f7494991-b325-8720-65d0-c18d7f414e92`. Its Async E3
seed 30022 stopped after step 37, whereas cell 33 used Async E10 and stopped
after step 61. Native rendering stalls are therefore not isolated to node2;
the exclusion below is a limited mitigation for the device with repeated
incidents, not evidence of a single defective GPU or a complete root-cause fix.

`recovery_placement.py` freezes those evidence hashes in `placement-node2.json`.
Its dispatcher adds explicit `--exclude=node2` only to the already allowed
second attempt, recording the exact command and placement hash in the durable
intent and receipt. The existing observer still waits for all first-array tasks
to finish; concurrency remains four and the total budget remains two attempts.
No task, seed, inference, scoring, worker code or accepted result changes.

For existing first-array tasks, `pending-plan` records an exact job-ID inventory
with original and proposed exclusions and unchanged resource requests.
`pending-apply` changes only `ExcNodeList` after rechecking ownership, array index,
PENDING state, resources, throttle and previous exclusions. Each mutation has a
durable intent and read-back receipt; uncertain operations stop for inspection.
Already running tasks are skipped. A PENDING-to-RUNNING race is rejected by the
controller: the verified Slurm 23.11.11
[implementation](https://github.com/SchedMD/slurm/blob/slurm-23-11-11-1/src/slurmctld/job_mgr.c#L13873-L13904)
allows a changed exclusion list only for pending jobs. Client and controller
versions are checked before preparing the inventory. The entrypoint never holds,
cancels, requeues, migrates, or changes `NodeList` for a running task.

After switching observers, retain the incident path and placement path on every
restart. `placement-completion.json` binds the final strict aggregate to this
scheduling evidence. This avoids a repeatedly implicated placement; it does not
prove a hardware or driver root cause has been eliminated.

## Single instrumented diagnostic

`diagnose_render.py` runs one diagnostic-only seed 30022 episode with the same
checkpoint, Async E3, H10, speed 0.125 and background selection as cell 32.
It loads the frozen evaluation module before wrapping native step and sensor
observation calls. Each additional state read and host synchronization has a
durable before/after marker; actual robot/object states and all camera poses are
recorded with non-finite locations. Native errors propagate unchanged. The
existing watchdog ignores these diagnostic logs and still diagnoses and cleans
the entire process tree if evaluation trace progress stalls.

These reads, host synchronization and fsync change wall-clock execution. A
successful diagnostic episode cannot prove the original hang has been fixed.
Its initial scene/images and policy commands must be compared with the original
cell; its output under `recovery-v1/diagnostic-seed30022/<job>` is never accepted
as a formal route or a retry attempt.

`diagnostic_slot.py` runs in remote tmux and records an audited throttle change
from four to three on the existing array. It waits until no more than three
tasks hold allocations before submitting exactly one one-GPU diagnostic with
`--exclude=node2 --no-requeue`. Intent is durable before submission; an unknown
receipt stops without resubmission. After accounting confirms a terminal state
and the diagnostic is absent from the queue, it restores array throttle four.
Accounting faults retain the reserved slot and retry reads. Restart follows the
same receipt; uncertain throttle changes stop for inspection. Existing running
tasks retain their allocations throughout.
Waiting for an array slot is bounded to 900 seconds. A diagnostic still pending
after 600 seconds receives cancellation of that receipted diagnostic ID only;
the authorized deadline also allows cancelling it if it races to running after
the pending snapshot. Its partial output is preserved and it is not retried.
The reservation remains until terminal confirmation and removal from the queue.
Definitive controller submission rejection restores throttle four immediately.
An ambiguous submission or throttle acknowledgement remains fail-closed for
reconciliation, because restoring capacity without knowing whether a job exists
could exceed the four-GPU limit. The submitted worker verifies its own source
SHA before loading the frozen experiment.

The instrumented policy diagnostic job 198486 completed 270 steps with no
non-finite state records. Its initial scene and RGB matched exactly, but its
first predicted chunk already differed from the original process. It therefore
did not replay the original commands. The observed policy key is derived from
episode seed and observation step, independent of preceding episode count;
checkpoint and reported configuration matched, while GPU placement differed.
The cause of the first prediction difference was not established.

`replay_prefix38.py` provides a separate pure-simulator experiment. It binds the
original trace/prefix by SHA, regenerates commands from the 13 recorded raw
chunks, verifies all 37 logged commands element-for-element as float32, and
reconstructs the blocked 38th command. Before any control step it requires the
original initial-state SHA and exact RGB equality. It then executes only those
38 commands with the existing diagnostic state hooks and no model server.
`replay_slot.py` preserves the reviewed capacity policy in a separate durable
output namespace, leaving the first diagnostic's source and receipts intact.
Outputs remain diagnostic-only. This experiment can test the original action
prefix, but cannot exclude interactions between inference and rendering sharing
a GPU, or the effects of additional state synchronization.

## Prepared capacity handoff (disabled until explicitly enabled)

`capacity8.py` is a separate scheduling sidecar. It is not automatically enabled
when GPUs become idle. Enabling requires an explicit root instruction plus
Reflex's versioned contract `bec3295041917778fff266e1f69438aaff469e70c108d6c08a10064861dd143f`,
controller `complete`, all 15 models and 21600 episodes,
432 accepted complete routes, a 144-group summary, independent final acceptance,
terminal Slurm accounting and no remaining Reflex jobs in the queue. Both SWEEP
diagnostics must already be complete and their temporary reservations restored.
The authorization pins these files and the original SWEEP plan/placement hashes.
The Reflex root is `recovery-20261208-fk-v2`. Its `final-acceptance.json` must be
independently produced with `schema=1`, `status=passed`, the contract ID and
`models=15,cells=432,episodes=21600`. `snapshot_files_sha256` must exactly bind
`contract.json`, `recovery-state.json`, `summary.json`, `summary.csv`,
`accepted-routes.json`, and `aggregation-protocols.json`. The gate checks the
controller's four aggregation hashes, 432 unique resolved result paths, exact
144 condition groups, immutable inherited routes and the original/new protocol
split of 288/144 cells (14400/7200 episodes). No task may span protocol revisions.
The independent `verification` must record `unique_resolved_result_paths=432`,
the two `protocol_groups` with IDs/cells/episodes, and true values for
`strict_task_all_h_e_mode_initial_pairing`, `all_artifacts_verified`,
`parent_and_new_receipts_unambiguous`, and `all_historical_jobs_offqueue`.
The sidecar binds that review instead of repeating full video/artifact IO. It
also rechecks every parent and new intent/receipt, current queue and terminal
accounting; the old parent remains paused and is never mistaken for completion.

The observer never submits or cancels a job. It waits for each original durable
batch receipt before an audited `ArrayTaskThrottle=8` update and full read-back.
The original plan continues to describe its baseline concurrency of four; the
override is separately identified by its authorization and per-array records.
Uncertain receipts or accounting cause read-only waiting; unexpected allocations
or identity changes stop the observer. Existing running allocations, per-cell
resources, exclusions, protocol and the two-attempt limit remain unchanged.
SIGTERM/INT checks run after queries and immediately before intent/mutation;
pausing never cancels submitted work. A pause after intent but before mutation
preserves the intent and requires read-back reconciliation on restart; an
unverified old throttle is not blindly mutated again.

Completion writes a separate sidecar linking the strict formal aggregate to the
capacity intervals. Success completion time is native simulation time. Measured
wall latency and throughput must be reported separately with the applicable
capacity, rather than treating the handoff as a protocol or model improvement.

## First-episode DeviceLost without progress

`recovery_initial_incident.py` handles the exact zero-complete-episode case: the
frozen isolated runner writes `progress.json` only after its first successful
worker exit, so a native failure during episode0 legitimately has no progress
file. The new entry requires its absence, `failure.completed_episodes=0`,
`requested_episodes=50`, the exact existing terminal DeviceLost stack, continuous
action trace beginning at step1, matching seed/worker path, first-batch receipt,
FAILED/1:0 accounting, and no complete cell/worker result. It never creates a
progress file. Schema2 adjudications bind ten existing evidence files, exact
absence path, both incident-entry identities, and byte-preserved stop/state.

The wrapper validates schema1 records through the unchanged original validator
and schema2 through its narrow validator, then delegates to the original node2
placement dispatcher. No queued worker, plan, receipt, successful route,
concurrency4, or two-new-attempt budget changes. A complete run additionally
writes `initial-incident-completion.json` binding the strict final aggregate and
all adjudications. The first supported live incident is194482_73, seed10000,
step70 complete/71 DeviceLost on node3 GPU2ea2886e-efdd-a3d5-8070-40da4f2180f3.

## Second-attempt node4/5 placement

`recovery_retry_placement.py` adds a separate `retry-placement-node45.json`
sidecar, binding the independently adjudicated incidents42 and73 on the same
node3 GPU UUID plus the original plan/node2 placement. Configuration must hold
the observer lock and precede any batch2 intent or receipt. It does not update
any extant RUNNING or PENDING job. At second-batch submission it verifies the
`gpu` partition still consists exactly of node2–5, requests `--partition=gpu`
and `--exclude=node2,node3`, and retains one GPU/job, concurrency4, no requeue,
and the two-new-attempt budget. It never uses a multi-node required nodelist.

The canonical batch2 intent/receipt truthfully add `partition=gpu`,
`exclude_nodes=[node2,node3]`, `retry_placement_sha256`, and
`retry_placement_entry_sha256`, while retaining the original baseline placement
SHA. A lost receipt is never blindly resubmitted. The capacity8 prepared entry
recognizes only this bound new receipt shape or the original node2 shape; all
Reflex acceptance and explicit enable gates remain identical. Final acceptance
also binds `retry-placement-completion.json`. This mitigates observed placement
risk; it does not prove node4/5 immune to the native rendering failure.
