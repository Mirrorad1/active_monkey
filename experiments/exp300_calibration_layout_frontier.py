"""Exp 300 predeclaration. Layout and read-policy frontiers on disjoint faults.

Keep Exp 299's sixteen worlds, guarded and nominal sensors, 12 tasks,
anchors, basis, existing/prospective read sites and common reserve.
Start with the same four basis readings. Each compared policy gets
one extra read and uses the public selective decoder, or abstains
entirely on a veto.

Use Exp 299's adjacent two-bit flips as the layout and policy design
bank. Use guarded tables with bits at distance two flipped as a
second, penalty-calibration bank. Remove guarded/design tables from
the second bank. Use the previous hidden windows and spikes as test
pools after removing all penalty-calibration tables. Deduplicate
each bank and restrict all outside banks to guarded-compatible basis
readings. Design and penalty stages score all even worlds only.
Test scores the common reserve. Report complete-access ambiguity
(total fault tables whose full legal signature matches a guarded
table) for each layout, independently of one-read coverage.

For each layout (existing and existing plus each candidate), train a
separate per-task/basis-history query for penalties 0,1,2,4,8,16.
Choose maximum design correct minus penalty times design wrong;
tie by fewer wrong, more correct, then smallest query. Aggregate and
retain correct, wrong and abstentions on both design banks. Choose the
added site maximizing design utility at penalty 4, then minimizing
design wrong, then lowest site. For existing-only and selected expanded
layout separately, choose the trained penalty maximizing utility
(correct minus four times wrong) on the second bank, then fewer wrong,
then lowest penalty. Freeze both choices before scoring the test pools.
Compare also to the original Exp 299 design-veto site and read rule.

Hypothesis: on window faults the selected expanded policy has at least
a 1/10 relative reduction in wrong reserve answers vs tuned existing-only
(require positive old errors) and loses at most 1/100 of all window
opportunities in correct answers. Require zero control errors/vetoes
for all guarded arms. Falsifier: any failed gate. INVALID for
missing/duplicate cells, non-disjoint design/calibration/test banks,
empty outside pools, reserve overlap, invalid masks, or unequal reads.
Window and spike outcomes stay stratified. Frontiers are the
finite penalty-grid tradeoffs; no complete Pareto coverage is presumed.
"""
