"""Exp 296 predeclaration. Transfer the finite calibrator to limit switches.

Ten positions 0 through 9. The 18 equally weighted sensor models have a
threshold t in 2..7 and optional dropout at t+1 or t+2. Output is one at
and above the threshold except the selected dropout. Noiseless. Three
one-bit balanced anchors report odd position, position >=5, or 2<=x<=6.
The 11 tasks are activation thresholds 2..8, intervals [2,6], [3,7],
[4,8], and odd position. Policy gets one anchor and one sensor read.

All arms first observe state 0. Only 2,4,6,8 may be queried afterwards.
States 1,3,5,7,9 are a shared reserve across tasks and arms. Certification
covers all ten worlds. Compare task-directed and information-guided
strategies at two adaptive reads, fixed reads 4 and 6, a no-adaptive-read
reference, and all four legal reads as an exhaustive calibration
reference. Read costs include state 0. Both adaptive strategies have
the same stopping rule and access to the same sensor class. Evaluate
the public finite calibrator across all 198 sensor/task pairs.

Hypothesis: task-directed transfer improves the decision/cost tradeoff.
POSITIVE requires both adaptive strategies to have zero reserve errors,
targeted to certify more than the no-adaptive reference, and either
targeted certifies at least 3 additional pairs versus information or
coverage ties and targeted saves at least 1/10 read per pair on average
across all 198 pairs. Falsifier: any conjunct fails. INVALID on missing
or duplicated pairs, unknown/over-budget/repeated queries, inconsistent
in-class evidence, reserve overlap, unbalanced anchors, or any arm with
higher coverage than the exhaustive legal-read reference.
Report separately an out-of-class sensor forced high at reserve state 1,
which preserves every legal calibration response. The shift is descriptive.
"""
