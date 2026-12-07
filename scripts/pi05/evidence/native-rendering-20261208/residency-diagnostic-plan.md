# Exact prefix with an idle resident policy server

This is a diagnostic, excluded from the formal 234-cell matrix and retry budget.
`replay_residency.py` executes A then B, in fresh subprocess trees on one Slurm
GPU. A uses the previously reviewed pure-simulator prefix worker. B starts the
unchanged `policy_server.py` with the formal interpreter, checkpoint and environment
first. Its original synthetic zero-image **sync then RTC warmup** completes before
readiness; `/info` and `/stats` are checked before starting the same simulator worker.
No real-observation inference is added. Before and after replay, predictions,
resets and errors must remain zero, establishing that B's server was idle.

Both arms reconstruct all 38 commands from the same frozen original cell32 trace
(37 recorded actions plus the blocked next action). The original worker verifies
initial state SHA and both exact RGB arrays before any action. Completed traces
are checked elementwise again. Both use identical state hooks, with only an added
monotonic timestamp. The worker's own `model_loaded=false` remains truthful: the
separate B server is represented by upper-level `server_resident=true`.
Before starting B's worker, the server PID must also appear as a compute process
on the allocated UUID with strictly positive GPU memory. This is checked again
after replay together with its unchanged `/proc` process start time. A missing
query, CPU fallback, N/A memory, or identity mismatch fails the diagnostic rather
than producing a successful residency comparison.

The sampler records wall/monotonic times, PID/start-time identities, per-process
GPU information from `nvidia-smi -q -x` (including graphics if exposed), host
MemAvailable/SwapFree from meminfo, process RSS, and readable cgroup-v2 memory
current/max/events/pressure. Unsupported fields and query errors remain explicit;
missing graphics memory is not treated as zero. Sampling is approximately 2 seconds
plus bounded query time, so brief peaks can be missed. Both workers' actual CUDA
UUIDs must match the single sampled allocation. The server's PID is recorded in
`server-before.json` and can be joined to sampled GPU processes.

Each arm uses the reviewed process-tree watchdog and cleanup. A failure stops the
sequence, preserves its evidence, and skips B. A success is fully reaped before B.
Server warmup failures, initial-state mismatches and native exceptions propagate.
No attempt is repeated automatically. A/B order and synchronization/fsync/measurement
overhead change timing; this is not a randomized comparison. B tests idle CUDA
context/model residency, not inference/render-kernel concurrency or all prior
episodes' allocator history.

`residency_slot.py` is a separately named copy of the reviewed prefix slot manager:
formal array 4→3, actual active≤3 before the one diagnostic GPU; terminal+offqueue
before restoring 4. Unknown submission receipts fail closed, never resubmit.
900-second slot deadline and 600-second pending deadline retain their audited
semantics. Outputs are isolated under `recovery-v1/diagnostic-residency-ab`.
The diagnostic alone uses `--partition=gpu --exclude=node2,node3,node4` (node5),
avoiding confirmed node4 host-memory pressure. Partition membership is checked,
and intent/receipt record this placement explicitly; existing formal jobs' placement
is untouched.

Interpretation: A passes/B fails supports investigating residency/initialization
or timing interactions, without establishing one cause; both passing means no
reproduction under these conditions, not a repair. A failing skips B rather than
continuing on a potentially unhealthy GPU. Formal worker, renderer, success rule,
initialization, retry budgets and accepted routes remain unchanged.
