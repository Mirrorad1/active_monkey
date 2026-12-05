"""Exp 306 predeclaration. Save reads when a sensor law is unknown.

Reuse the two Exp 305 polarity supports, tasks, basis, reserve,
calibration sites and anchors exactly. The law identity is hidden.
Compile exact partial decoders on the deduplicated union. Evaluate
both sides of all Exp 305 pairs and the same 811 confirmation pairs.
This is a new policy comparison on the already audited test banks.

Compare exact anchor-only, optimal union singleton, a fixed union
pair (7,11), and an adaptive union policy that reads site 11 first.
If its signal is zero, read site 7 and use the fixed pair's decoder.
If its signal is one, stop and use the union decoder with only site
11. The adaptive arm uses no other inputs. Also report a descriptive
known-law oracle using the original direct singleton and parity pair.
All sensor arms use exactly one reserve sensor bit per opportunity
and one supplied anchor bit with no position input. Count calibration
reads separately, with four basis reads before every diagnostic arm.

Show a conflicting pair of compatible reserves after every legal
non-reserve reading is known in an ambiguous case. This witness
must share the basis, all diagnostic readings, chosen anchor bit
and sensed bit at the reserve decision, and have opposite targets.

Hypothesis: all union arms make zero wrong answers on both complete
supports. On each confirmation side, the adaptive policy matches
the fixed pair's answer and wrong masks for every sensor and task;
beats the optimal singleton by at least one correct answer per
sensor in aggregate; and uses at most seven extra calibration reads
per four sensor-task cells compared with two per cell for fixed.
The complete-support audit tests exactness and reports the full
coverage and cost. Falsifier: any failed conjunct or absent collision
witness. INVALID if the frozen inputs or membership change, or if a
policy uses any forbidden observation, wrong cost or hidden law label.
The oracle comparison is descriptive. No claims beyond these supplied
deterministic supports and trusted basis, anchor and task definitions.
"""
