# Native-rendering recovery evidence snapshot

This small archive records seven first-attempt infrastructure failures observed
during the frozen SWEEP π0.5 formal evaluation. It is a historical diagnostic
snapshot, not final benchmark results or a live progress report. Large raw logs,
traces, images and videos remain at the paths recorded in the JSON index.

- `infra-evidence-index-v1.md`: readable incident table and interpretation limits.
- `infra-evidence-index-v1.json`: job/condition/GPU/Slurm identity, preserved
  partial paths and SHA256 inventory for four DeviceLost and three watchdog
  incidents. The 158 partial episodes are excluded from formal aggregation.
- `background-family-controls-72.json`: 72 complete cells, 3600 episodes;
  AI2THOR accounts for334 episodes. This snapshot predates incident77 and records
  six failures; incident77 also uses AI2THOR2. Conditions share seeds and are not
  independent samples. No background is removed from the formal protocol.
- `asset-static-summary.json`: compact findings from the exact scene0/2/8 assets,
  with the full remote report SHA. All317 referenced GLBs parsed and5310902
  floating accessor values were finite. No upstream authoritative checksum
  comparison, texture decoding, BVH construction or GPU rendering was performed.
- `check_ai2thor_assets.py`: the exact CPU-only checker used for that report.
  It imports only Python standard library and the already installed NumPy,
  reads assets without modifying them, and exclusively creates a new evidence
  JSON at its explicit `OUT` path. A second run at the same path fails instead
  of overwriting the original report. Paths are specific to the recorded setup.

The evidence supports precise, bounded recovery and documents a native camera
render/readback failure. It does **not** establish that the driver/SAPIEN root
cause is fixed or that any node is immune. Retries retain the original maximum
of two new whole-cell attempts; valid low-success-rate cells are not retried.
Only complete, validated50-episode cells contribute to the formal11700 episodes.
No frozen evaluation worker or asset was changed to create this archive.

## Later exact-prefix residency diagnostic

The following separate snapshot records job **204434**, after an eighth native
incident had occurred. It does not revise the seven-incident v1 index above.

- `residency-diagnostic-plan.md`: reviewed A/B design and scheduling boundaries.
- `residency-204434-results.md`: both arms completed the exact 38-action prefix;
  idle model residency did not reproduce the failure, which is not a repair.
- `residency-204434-summary.json`: measured resources and **18 SHA references**
  to key diagnostic artifacts.
- `residency-204434-review.json`: independent runtime PASS, with **40 diagnostic
  file hashes**, plus slot/source identities, positive B residency evidence,
  strict initial/RGB/action checks and historical/current capacity verification.
- `historical-replay-feasibility.json`: exact actions are recoverable for preceding
  episodes, but original noninitial model images/proprioception are not saved.
  Every simulator episode is a separate process; the policy server persists.
- `review_residency_204434.py`: exact independent CPU verifier. It checks existing
  artifacts and current Slurm state, never launches GPU work, and exclusively
  creates `review.json`; rerunning against the existing review cannot overwrite it.

Large GPU/process samples, state dumps, initial images and action traces remain
remote. Formal four-GPU capacity was restored after diagnostic termination and
queue disappearance. The diagnostic is excluded from all official results and
does not extend the two-attempt formal recovery budget.
