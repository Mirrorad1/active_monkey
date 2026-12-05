"""Exp 303 predeclaration. Test explicit error caps for two fault families.

Freeze the Exp 302 two-policy shortlist and retain both original query
maps and a suppressed-answer version of each, in that order. Learn each
suppression mask solely from Exp 301 population and Exp 302 population
and outside tables. If a task gives a wrong answer at a reserve world
for a (basis readings, diagnostic signal) transcript on any development
table, withhold that task/world answer on that same transcript. Keep the
same one-extra-read budget and the same 48 opportunities per sensor.

Fresh window family: force either label on a contiguous width 5, 6 or 7
window of a guarded table and XOR two distinct positions outside it.
Fresh spike family: XOR two or three distinct prospective sites and
one or two distinct reserve sites. Outside stress: XOR two distinct
existing diagnostic sites and three distinct reserve sites. Deduplicate,
require a guarded-compatible basis, exclude the guard and all Exp 299
through 302 banks, and assign any overlaps to window first, spike
second, stress last.

Preflight each family using the larger of 1/8 and the two masked
policies' observed development failure fractions (Exp 301/302
populations combined for window and Exp 302 outside for spike).
Take the first n from ceil(N/2) to floor(4N/5) with an upper bound
at projected ceil(n * rate) at most 1/5, using alpha=1/160 for four
candidates and two families. Abort before fresh scoring if infeasible.

For 16 paired splits indexed 0..15 use independent Random seeds
30300+2*i for window and 30301+2*i for spike. Sample uniformly
without replacement. All arms share both tuning samples and holdouts.
A sensor fails if any of its 48 reserve answers is wrong. Choose most
correct on the two tuning sets combined, ties by fewer tuning sensor
failures then frozen candidate index. Joint eligibility requires exact
remaining-failure bounds <=1/5 separately on both declared families.
The window-only ablation drops the spike bound and shares the scores,
alpha and budget. The generic reference is the original unmasked
generic policy. None is a no-read, all-abstain fallback. Bounds apply
to one randomized split. Stress and overlapping repetitions are
descriptive.

Hypothesis: joint deploys in at least 12 of 16 splits with no
held-out cap breach on either declared family, at least as many pooled
correct answers as generic on each family, and at least 10 percent more
pooled correct answers over the two families combined.
Falsifier: any failed conjunct. INVALID for bad isolation, empty or
duplicate banks, incorrect partitions, wrong mask construction,
invalid decoder masks or mismatched diagnostic costs. The stress family
and window-only ablation do not enter the primary gate.
"""
