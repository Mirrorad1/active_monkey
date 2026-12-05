"""Exp 293 predeclaration. Matched-budget motor-probe calibration allocation.

Primary truth bank is all 64 ordered parity sensor pairs on three binary
facts. Adapt Exp 292's task-informed choice among one-bit anchors, nine
Boolean tasks, two-probe budget, and locked and open availability modes.
Use 12 paired panel designs, the six permutations of basis states (a,b,c)
=(1,2,4) crossed with both probe orderings. Concentration panels are
((a,b,c),(a,)); split panels are ((a,b),(a,c)). Each arm receives four
labels, one each from b and c and two from a. Deployment uses the same
five untouched worlds (0,3,5,6,7) in every cell. Evaluate 1536 paired cells.

For each allocation, certify one common legal policy over all models
consistent with the panel and all eight worlds. Nominal sensors are
parity functions. Protected sensors permit each probe's parity output
to be XORed with either no interaction or a single two-fact AND term.
This class includes both channels interacting simultaneously. The
protected audit separately flips either one channel on the states where
a pair of motor facts are both 1 (six single-channel shifts). These
shifts preserve all calibration labels. A false claim is a certified
task with any wrong or undefined action on a reserve state. For shifted
false claims take the union of failures over the six shifts. Compare
also to a no-calibration policy with the same flexible one-bit budget.

Primary hypothesis: nominal concentration yields at least 1/9 greater
macro coverage than nominal split with zero in-class false claims in
both arms. Protection hypothesis: protected concentration has zero
shifted false claims, nominal concentration has some, AND protected
concentration retains at least 1/18 more coverage than the no-data
reference. Falsifier: any failed conjunct rejects its hypothesis.
POSITIVE if both pass, MIXED if exactly one passes, NEGATIVE otherwise.
INVALID for missing or duplicate pairs, calibration count or multiset
mismatch, overlap with the five reserve worlds, nominal truth missing
from its fitted sets, or any shifted truth missing from the protected
sets. Keep the earlier studies and shift types separate.
"""
