"""Exp 298 predeclaration. Can one diagnostic veto hidden sensor faults?

Worlds 0..11. Nominal sensors have threshold 2..7 and optional one
dropout at threshold+1 or +2. Guarded family includes each nominal
table, force position 1 high, force position 11 low, and both.
Deployment uses one anchor and one sensor read, with 11 tasks as in
Exp 296 except odd position spans all 12. The three anchors are odd,
position >=6, and interval [3,8]. Certification uses all 12 worlds.
Initial calibration queries (0,4,8). The diagnostic options are
(2,6,10). Global reserve positions are all odd.

Construct a disjoint design bank by flipping two adjacent bits of
each guarded sensor and excluding guarded tables. Evaluation pools:
force either label on a contiguous three-position window of each
guarded sensor, and flip one odd position of each guarded sensor.
Deduplicate within each pool and remove all guarded or design tables.
Retain evaluation truths compatible with at least one guarded
sensor on (0,4,8); each pool is reported separately. Score all
guarded truths as a positive control, never as outside errors.

Narrow and guarded no-extra arms use the same initial readings.
Four guarded arms each spend one extra read: fixed 6, balanced
model split, generic fault-veto, and task-weighted fault-veto.
A veto is an output absent across all guarded initial models.
Generic maximizes design-bank vetoes among tables consistent with
the initial readings. Task-weighted first maximizes vetoes of
design tables on which the prior guarded decoder errs on any even
world. Ties use generic vetoes, then balanced split, then smallest
query. No reserve outcomes or outside-test truth choose a query.
After the diagnostic, abstain on inconsistent evidence or use the
public selective decoder of the updated compatible set.

Hypothesis: on hidden window faults, task-weighted achieves at
least a 1/10 relative reduction in wrong reserve answers versus
generic (require positive generic wrong count), and loses at most
1/100 of all reserve opportunities in correct answers. Require zero
wrong answers or vetoes in all guarded arms on in-class controls.
Falsifier: any gate fails. INVALID for missing/duplicated cells,
empty outside pools, design/evaluation overlap, reserve calibration
overlap, invalid query count or outcome mask. Reserve-only faults
are a descriptive impossibility check: no legal diagnostic may
veto any initially compatible such truth in the spike pool.
"""
