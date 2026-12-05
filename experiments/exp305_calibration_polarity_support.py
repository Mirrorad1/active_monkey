"""Exp 305 predeclaration. Test which readings certify sensor polarity.

Keep the Exp 304 basis, reserve, candidate query sites, tasks and anchor
menu. For each guarded-compatible basis history let k be its count of
leading zero bits. Let the nominal reserve code be a rising step with
either k-1 or k leading zeros, then XOR every reserve bit with a common
polarity bit. Basis bits stay unchanged. The boundary choice and the
polarity are both free. Free every candidate diagnostic bit except
site 7. In the direct family site 7 equals polarity; in the parity
family site 7 XOR site 11 equals polarity. Pair on the complete common
latent tuple. Thus the twins match on reserve and differ only in site 7
when site 11 is one. Across the full families both corresponding basis
and reserve marginals and complete diagnostic-word marginals match.

Use the supplied complete support to compile each policy. Score first
on fresh evaluation pairs, keeping only pairs whose two tables are
outside the Exp 304 prior and all three Exp 303 evaluated banks. Fresh
means new truth tables relative to those studies, within known support.
Score the two full supports as correctness controls. Freeze all laws
and comparison criteria before computing fresh outcomes.

Per task and transcript, choose the supplied anchor and a partial
decoder of its bit and the current reserve sensor bit to maximize
correct coverage on the surviving support. Answer only if every
compatible occurrence of that input has the same target label.
Ties choose the earliest anchor. Compare anchor-only (no calibration
or sensor read), basis-plus-sensor (four calibration reads), best
one-extra-read (any legal site, maximize support coverage per task and
basis history, tie lowest site), and fixed pair (7,11) plus basis.
Every sensor arm uses one deployment sensor bit and no position index.
Record an explicit same-input, opposite-label collision from the
parity one-read arm. Report direct one-read policy applied to the
parity twin as a descriptive fault-law transfer check.

Hypothesis: all within-family comparisons make zero errors on their
full supports. In fresh pairs, direct one-read beats its anchor-only
and basis-plus-sensor controls by at least one extra correct answer per
sensor in aggregate; parity basis-plus-sensor and one-read tie
anchor-only in aggregate; and parity two-read matches direct one-read
in the correct count of every fresh pair with a strict aggregate gain
over parity one-read.
Falsifier: any failed conjunct. INVALID for wrong bank construction or
membership, missing/duplicate pairs, unequal paired reserve truth,
mismatched marginals on complete support, missing read arms, or changed
legality, cost or information allowed by the interface. All results
concern deterministic synthetic sensor laws with supplied anchors.
"""
