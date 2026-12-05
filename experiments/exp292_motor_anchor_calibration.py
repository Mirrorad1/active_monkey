"""Exp 292 predeclaration. Motor-anchor certificates from partial calibration.

True models are all 64 ordered pairs of parity probe masks on three binary
facts (0 through 7 per probe). Evaluate the nine tasks and both probe modes
from Exp 291 with a two-probe budget. Use one-bit anchors 1,2,4. The anchor
supplier knows the task but neither the true model nor the deployment world.

Three panels of labelled calibration states, listed per probe, are
((1,2,4),(1,2)), ((2,4),(1,2,4)), and ((1,4),(1,4)). Calibration is
offline, with a separate reset for each observation. Reserve all five
worlds other than 1,2,4 for deployment. Keep all probe models consistent
with the panel and all eight world states in version-space planning.
Deploy the exact policy tree that achieved the guarantee. Missing
branches count as failures. Tie-break by ascending anchor and probe.

Compare flexible certificate (first successful anchor) to each fixed
anchor with identical calibration and robust planning, no-data flexible
certificate over all 64 models, and a flexible plug-in policy built from
the lexicographically first consistent model. Coverage means fraction of
tasks certified. A false claim is an asserted guarantee with at least
one wrong or undefined reserve-world action.

Hypothesis: version-space certification improves coverage while keeping
reserve-world guarantees in the modeled class. POSITIVE requires zero
version-space false claims, coverage advantage at least 1/9 over no data
AND at least 1/18 over the strongest fixed anchor on all 384 primary
cells (64 models x 3 panels x 2 modes), and at least one plug-in false
claim. Falsifier: any conjunct fails. Instrument INVALID if a cell is
missing or duplicated, anchors are not balanced on the eight-state
prior, true model is not in its version space, or the deployment bank
overlaps the calibration bank. Log coverage and false claims jointly.

Separately repeat reserve execution with scan flipped only at state 7,
which was not calibrated. This deliberately off-model audit is
descriptive and never changes the primary verdict.
"""
