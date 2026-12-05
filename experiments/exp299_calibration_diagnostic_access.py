"""Exp 299 predeclaration. Does one new diagnostic location improve decisions?

Sixteen positions. Nominal sensors have threshold 2..9 and optional
dropout at threshold+1 or +2. Guarded union adds force 1 high, force
13 low, and both. Tasks: thresholds 2..10, intervals [3,8] and [5,10],
and odd position. Balanced one-bit anchors are odd, >=8, and [4,11].
Decide using one anchor and one sensor read. Planning uses all worlds.
Basis 0,4,8,12. Existing diagnostics 2,6,10,14. Candidate new diagnostic
sites 3,7,11,15. Common deployment reserve 1,5,9,13.

Design bank flips two adjacent bits of guarded tables then excludes
guarded tables. Held-out windows force either bit on any contiguous
three-position window. Held-out spikes flip one reserve position.
Deduplicate each pool, exclude all guarded and design tables, and
retain only tables consistent with some guard on the basis. Use the
guarded tables as in-class controls. Score each outside pool separately.

Choose one added site on the design bank only. For each initial history,
count consistent design faults that each query vetoes against the
compatible guarded models. For a candidate site, sum over histories
the maximum count using existing sites plus the candidate. Maximize
that sum and tie by lowest site. Compare existing-only and expanded
query menus; each selects the maximum veto count for its history, ties
by balanced split then smallest site, and takes exactly one extra read.
Also report forced use of the added site and guarded with no extra read.
Use the public selective decoder after the query or abstain on a veto.

Hypothesis: on hidden window faults, access cuts wrong reserve
answers at least 1/10 relative to existing-only (existing errors
positive), with correct-answer loss no more than 1/100 of all window
reserve opportunities. Require zero control errors/vetoes in all arms,
and at least one window table indistinguishable on the full existing
menu but vetoed by the expanded policy. Falsifier: any failed gate.
INVALID for missing/duplicate cells, empty or contaminated pools,
reserve overlap, mismatched read budgets, or output masks outside
the reserve. Reserve-only spike vetoes are a descriptive check.
"""
