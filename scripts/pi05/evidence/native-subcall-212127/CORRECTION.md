# Diagnostic correction, not a native fix

The implementation and independent review both missed that the real trace has
RGB hashes only for request 0. The frozen `policy_server.py` deliberately emits
null for requests 1–5. V1's direct dictionary indexing therefore raised TypeError
at the second request, after ten completed actions in each arm. GPU job 212084
ended FAILED 1:0 in 24 seconds. Both simulator child processes were reaped and
the launcher recorded offqueue with an empty own-user queue. No watchdog or
debugger intervention occurred; no native-failure conclusion is justified.

The v1 source, review, original attempt artifacts, launch intent/receipt and
complete diagnostic outputs are preserved in the sibling directory. The reviewer
also wrote `review-correction-212084.json` there, independently acknowledging the
missed assumption. Historical plan statements are now visibly marked corrected;
their previous bytes were archived before annotation.

V2 preserves unknown as an explicit state, checks every actual request boundary
in the CPU regression, and separates A/B equality from original-data coverage.
A known match for request 0 cannot establish RGB/proprio equivalence over the
whole original trajectory. The native bug itself remains unreproduced by a
dependable minimal test. V2 requires new review and new explicit root scheduling;
it cannot reuse the old launcher intent or silently become a third formal attempt.
