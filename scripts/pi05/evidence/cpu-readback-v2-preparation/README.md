# CPU-owned readback protocol: preparation accepted

Independent preparation review passed; **no GPU pilot or formal evaluation has been run**. This branch isolates the new implementation from the original checkout, SDK/venvs and 233 accepted original-protocol cells.

- Protocol: `e57c7c687ae7aecf154f638d6cc76bc034036f27bb1f19153b0a91358bf0734e`.
- Pilot: six conditions (sync/async/RTC × E3/E10), each six consecutive episodes, seeds10036–10041: **36 episodes**, one persistent real policy server per condition, fresh simulator per episode.
- Formal: new protocol independently repeats all v=0.4 indices216–233: **18 cells / 900 episodes**. No original result is reused. H10/d2/20Hz/checkpoint8000/185 backgrounds/domain randomization and original termination rules remain unchanged.
- Both stages: up to four concurrent single-GPU jobs on node4/5,8CPU/64G/no-requeue. Pilot90min, formal4h. Exactly one attempt per cell; no automatic retry. Formal requires separate activation plus independent complete pilot acceptance.
- New source root: `/shared/home/jianzhongchen/Projects/SWEEP-Bench-cpu-readback-v2`; output root: `/shared/public/jianzhongchen/SWEEP-Bench/pi05/cpu-readback-v2`.

## Evidence

[Independent preparation review](preparation/review.json), [preparation manifest](preparation/preparation.json), [pilot contract](contracts/pilot.json), [formal contract](contracts/formal.json).

CPU validation:47 simulator/control/collector/watchdog tests,3 policy tests forced to CPU,1 incremental formal acceptance gate test. The reviewer independently repeated the18 new tests, verified all new protocol/SDK identities, old576 source hashes and old partial233 snapshots. Full checkpoint SHA verification of all36 files was performed before and during contract preparation; the independent review checked manifest identity and sizes.

The new process-local renderer override preserves actual incoming texture order, copies each CPU readback immediately into owned C-contiguous storage, keeps native dtype, then returns to the original verified CUDA device. Unknown camera/texture/backend paths reject. `PYTHONHASHSEED` is cleared before each real Python interpreter starts; diagnostic fixed hashing, per-frame NPZ/typed-state sampling and GDB are not used. The original action-loop and policy Runtime ASTs are unchanged.

The earlier single-frame and59-action A/B compatibility diagnostics support this candidate; they do **not** prove the native stall cause has been fixed. The real-policy pilot does not restore the allocator history of episodes10000–10035. The original failed attempts remain unchanged. Any future launcher is separately reviewed and must bind durable intent/receipt, resource readback, benchmark-owned locks, activation and this frozen protocol. Other projects' jobs are not cancelled or required to leave the queue.
