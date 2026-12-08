# Diagnostic 212127: completed; native stall not reproduced in this replay

This is a diagnostic result, **not a repaired renderer or a formal benchmark
result**. The original incomplete formal cells and their attempt budgets remain
unchanged. This run does not establish equivalence to the entire original policy
history.

| Arm | Returned diagnostic actions | Process exit | Wall time | Initial state/RGB |
| --- | ---: | --- | ---: | --- |
| Bare fixed-action replay | 59 | 0 | 15.068 s | Exact original match |
| Marked fixed-action replay | 59 | 0 | 14.066 s | Exact original match |

Slurm job **212127** completed `0:0` in 30 seconds on node5. Both arms used
GPU `GPU-221aed13-6c01-f30e-bba3-aa8de19e7fb9`, PCI `0000:b8:00.0`.
The original 211976_33 failure used `GPU-e8b84509-bb0f-2367-8366-a87eb1272f94`;
this was the same node, **a different physical GPU**.

The two arms agree on all 59 recorded actions, success/done flags and fixed-camera
RGB hashes, plus both RGB views and regenerated proprio at six request boundaries.
The first 58 actions match the original completed trace; action 59 is reconstructed
from the last recorded chunk and had **not** returned in the original failure.
Diagnostic action 59 returned `success=false, done=false`, at 2.95 seconds of
simulated time. This prefix is not a completed benchmark episode.

Original-data coverage is explicitly **one request known and matched, five
unknown**. Original noninitial RGB, complete proprio/history and original hash
order are not reconstructed. Thus `ab_equivalent=true` but
`all_original_requests_verified=false` and
`full_original_trajectory_equivalence_verified=false`. The machine-readable
interpretation is `not_reproduced_fixed_actions_limited_original_coverage`.
There was no model process or original persistent policy GPU pressure.

The marked arm contains 3,698 markers. Every entry has a matching exit:
305 capture calls, 610 `get_picture_cuda`, 610 `.torch()`, 264 RGB `.cpu()`,
59 `env_step`, and one explicit reset. The last marker is step59/poststep RGB,
wrist camera `.cpu()` exit. There are no unmatched native calls, marker errors,
watchdog timeout or native debugger intervention. No native stack was triggered
or obtained; that is absence of a triggered capture, not proof of the old
failure's C++ location. The bare arm has 120 reset/step markers.

Actual observed capture order is head, side+Y, side−Y, wrist, hand. The first
four read Position then Color; the hand camera reads Color then
PositionSegmentation. The unchanged sensor pipeline still includes that hand
camera even though policy RGB extraction uses only the four configured inputs.
Order is observed under the new fixed hash seed 0, not the original unknown seed.

Each worker exited normally after its `env.close()`/marker cleanup path and the
supervisor's bound `clean_tree`/`proc.wait` path. Slurm terminal accounting and the
own-user empty queue are saved in `runtime-212127/launch-v2/offqueue.json`.
No direct compute-node SSH or claim of inspecting node5 `/proc` is made.

The single submission is auditable through the new `launch-v2/intent.json`,
`submission-response.json` and `receipt.json`. The intent binds source/review,
observer evidence, exact 24 terminal array children, terminal old diagnostic
212084 and the live empty own-user queue. Submission held all three existing
scheduler locks. The launcher did not retry, cancel formal jobs or modify routes.

All local runtime artifacts are in `runtime-212127`; `runtime-audit.json`
records marker pairing/counts and `SHA256SUMS.json` binds the snapshot. The
corresponding remote output is:

`/shared/public/jianzhongchen/SWEEP-Bench/pi05/formal/33a4a5a33a5da343/recovery-v1/diagnostic-subcall-211976_33-v2/212127`

The earlier diagnostic **212084** remains preserved as a harness error:
both arms stopped after ten actions due to the incorrect nullable-hash assumption.
That failure and its review correction are not relabeled or discarded. V2 fixed
that harness bug with real-fixture worker-loop CPU red/green evidence; it did
not fix the intermittent native renderer fault.
