# Capacity override remains disabled until complete acceptance

The prepared capacity gate recognizes only Reflex's sealed
`startup-replacement-v2` exception for cell454: three total submissions, at most
two effective evaluations, both original failures retained. Every other cell
remains limited to two submissions. The profile SHA is
`cd369526220d4cc4a6810c0d03a4fcaa3fb4b2270de6c9af9d6dd985f66dfb8f`;
its independent review SHA is
`0c08af00c28b783adb1a93d1f0513405cc629cdeffd448d97eac5e0ae42eadfa`.

The original six final-acceptance snapshot keys stay unchanged. An additional
`budget_supplement` object must exactly contain: `target_index=454`,
`max_submissions=3`, `max_effective_evaluations=2`, `profile_sha256`,
`review_sha256`, `budget_report_sha256`, `replacement_intent_sha256`,
`replacement_receipt_sha256`, and `verified=true`. The budget report must be
verified, bind the current complete state, preserve the original history and
select the complete third attempt. Every new receipt at sequence≥3 must bind
the reviewed profile and review hashes. Receipt/history correspondence and
submission counts are checked independently.

This preparation does not authorize expansion. Fifteen models,432 unique cells,
21,600 episodes, strict protocol/task pairing, independent final acceptance and
all historical Reflex jobs off queue are still required, followed by explicit
root enable. The completed A/B diagnostic is now included among the required
restored diagnostic slots. No Slurm mutation or authorization file was created
during preparation. SWEEP's original two-new-attempt budget is unchanged.

Validation:25 local/remote CPU tests passed; independent review reran the18
existing checks and7 supplemental checks. Independent review passed with source
SHA `61f78cb735816aaf0c4a42ea667f4668fdbc62bf9e0aeb995832727103a965b5`.
The live gate still rejected the absent final acceptance at review time.
