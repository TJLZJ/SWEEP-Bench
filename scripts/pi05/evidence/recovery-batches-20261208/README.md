# Bounded recovery attempts: 194482 and 211976

This is a historical infrastructure-evidence snapshot, not a completed benchmark report or a renderer repair.

The original 15 complete cells were reused unchanged. First recovery array 194482 evaluated the other 219 cells: 195 completed and 24 failed (17 watchdog stalls and 7 explicitly adjudicated native `vk::Device::waitForFences: ErrorDeviceLost` errors). Its 688 completed partial episodes remain in the failed directories and are excluded; 135 even earlier partial episodes remain separately retained. No low-success result was retried.

After all 219 jobs were terminal and the default active queue was empty, only these 24 failed cells received the second and final allowed new whole-cell attempt, array 211976. It ended with 20 COMPLETED/0:0 and four failures, indices 32, 33, 73 and 221. Their evidence files bind both batch receipts, source plan, resource records, trace, logs and initial state/images. Each records `used_new_attempts=2` and `retry_authorized=false`; no third attempt was submitted. The four failed second attempts contain another 131 partial episodes, excluded from candidate complete-cell results.

The first batch's 24 failures all used AI2THOR assets, but the second failure of cell 73 used ReplicaCAD scene 44. This falsifies an AI2THOR-only characterization. These are correlated paired evaluation conditions, not independent causal observations. Earlier static mesh checks covered only AI2THOR scenes 0, 2 and 8; they cannot be generalized to other scenes or to GPU correctness.

After the second batch ended, the capacity observer was paused with its process exited and lock released, preserving the original capacity authorization and completed overrides. A separately authorized diagnostic is outside all formal result denominators. Formal `state.json` remains `needs_attention` with 210 accepted routes; the 20 additional complete outputs require independent validation and explicit reconciliation. Do not describe all 234 cells as complete.

The original protocol, checkpoint, worker, success thresholds, initial-state checks and two-new-attempt budget were not changed. All original partial and failed outputs remain intact. Completion time is native simulation first-success time; the audited 4-to-8 GPU resource periods affect wall throughput and must not be interpreted as a policy speed improvement.
