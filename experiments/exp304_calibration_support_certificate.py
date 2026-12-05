"""Exp 304 predeclaration. Can exact support checks replace a learned mask?

Keep the Exp 303 targeted and generic query maps, supplied guard,
tasks, reserve, and its targeted learned position mask. Compare six
arms: targeted, learned, exact-position, exact-observable, generic,
and anchor-only. For each targeted transcript treat both values of
each reserve sensor bit as possible. The four readings and diagnostic
site are disjoint from reserve, so either local value extends to a
full table. Exact-position suppresses a world if either value there
would produce a wrong answer. Exact-observable instead suppresses an
original decoder entry if any reserve world with that anchor bit and
sensor value would make the entry wrong. Keep the anchor and every
other original reachable answer. This arm uses the original
observations, without position at prediction time. Exact-position
and learned are position-aware references. Anchor-only picks the
earliest anchor with maximum reserve coverage using just consistent
target labels within the two anchor groups. It has no calibration
reads. All other arms use the archived four basis and one diagnostic
reads per task and the same reserve anchor and sensor inputs.

The full domain contains every 16-bit truth table whose basis history
occurs in the guard. Exhaustively audit each arm on it. The fresh
complement is the full domain minus the Exp 303 excluded truth list,
all three Exp 303 evaluated families and the Exp 303 development
tables. Report each previous family separately as a replay control.
No training or choice uses the fresh pool. For an unsupported basis
history the diagnostic maps are undefined and outside this claim.

Hypothesis: exact-observable produces zero wrong answers on the full
domain and retains at least 90 percent of the learned arm's correct
answers on the fresh complement, with positive learned coverage.
Falsifier: any failed conjunct. Check exact-position correctness and
all six arms' coverage and failures separately. Anchor-only and
generic are descriptive comparisons. INVALID on malformed or
missing keys, empty fresh bank, membership mismatch, extra reserve
information in exact-observable, read-budget mismatch, or failure
to reconstruct the frozen Exp 303 original and learned results.
The exact scope assumes a fixed sensor table and correct supplied
anchor and task labels. Exhaustive counts are uniform table counts,
with no claim about field frequencies.
"""
