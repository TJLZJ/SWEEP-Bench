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
