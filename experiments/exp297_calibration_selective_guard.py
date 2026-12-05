"""Exp 297 predeclaration. Selective decisions under bounded sensor faults.

Use the Exp 296 limit switches and 11 tasks. For each of the 18 base
truths audit four deployment scenarios: clean, force state 1 high,
force state 9 low, and both. The guarded space is the union of these
sensor tables, deduplicated. All variants have the same even-position
calibration responses as their own clean model. All arms use one
supplied binary anchor and one deployment read. Shared holdout states
are 1,3,5,7,9, with all ten worlds used for planning and certification.

All arms start with a read at state 0. Nominal full, guarded full, and
guarded selective each also read 4 and 6. Full arms use the finite
calibrator and abstain on the whole task when they lack a certificate.
Selective arms answer just when their observation branch has one answer
across all compatible model/world pairs. Choose the anchor maximizing
total answerable worlds across uniformly weighted distinct consistent
sensor tables, ties in anchor order. Report the prior selective
reference after only the state-0 check. Adaptive selective can instead
read up to two of 2,4,6,8, optimizing total safe answered worlds over
the same uniform version prior, then total reads, then lower query.
Include stopping now as a legal action and retain the static decoder
chosen by the same selective rule. The planner scores all ten states.

Hypothesis 1: fixed selective improves answered reserve fraction by
at least 1/10 over guarded full with zero errors in both guarded arms;
nominal full has at least one modeled-shift error. Hypothesis 2:
adaptive selective matches or exceeds fixed selective reserve coverage
while saving at least 1/10 read averaged over 198 base-model/task cells,
with zero modeled errors. Falsifier: any failed conjunct rejects its
hypothesis. POSITIVE if both pass, MIXED if one passes, NEGATIVE otherwise.
INVALID for missing/duplicate cells/scenarios, overlap, inconsistent
models, query/budget violations, or errors not a subset of answers.
Report separately a bit flip at state 5, restricted to sensor tables
outside the guarded class. This fifth scenario is descriptive.
"""
