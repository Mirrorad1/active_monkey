"""Exp 295 predeclaration. Calibrate for decisions that depend on cross-talk.

Keep Exp 294's 112 sensor truths, original 17 tasks and reserve worlds
(0,3,5,6,9,10,12). Add 18 equally weighted pair tasks: for each of the
six pairs use its AND and its AND XOR each one of the other two facts.
Run all 3920 sensor-task cells. Each controller may use one known motor
fact and one binary sensor read at deployment. Certificates cover all
16 worlds. Task is known when choosing the calibration schedule.

All calibration arms first read basis states 1,2,4,8. Legal extra reads
are 7,11,13,14,15. Detection reads 15 and stops. Full identification
uses the three triples 7,11,13, then stops. Exact reference sees the
true sensor at deployment and uses the same anchor and observation.
Targeted and information arms each have at most three extra reads.
Both stop immediately if a common valid policy exists or no consistent
sensor could support the task even if known. Information chooses the
split maximizing its smaller child, ties by smallest query. Targeted
uses dynamic programming to maximize the count of certifiable sensor
truths at the remaining horizon, ties by minimizing total reads over
the surviving uniform sensor hypotheses, then by smallest query. Both
use only calibration results to select a policy. Score coverage and
the reads used, including the four basis reads for every paid arm.

Hypothesis: on pair tasks full identification exceeds detection by
at least 1/10 of the exact-feasible pair cells. Targeted matches exact
coverage in every cell and saves at least 1/10 mean read versus
information on the exact-feasible pair cells. Require information
also reaches exact coverage there to interpret this as a matched cost
comparison. POSITIVE if all gates pass and no false reserve action
in any arm. Falsifier: any gate fails. INVALID for missing or duplicate
cells, reserve overlap, unknown query, response or belief inconsistency,
or budget violation. Retain the original tasks as a descriptive cohort.
"""
