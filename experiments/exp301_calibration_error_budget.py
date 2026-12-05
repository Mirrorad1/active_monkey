"""Exp 301 predeclaration. Select a diagnostic policy with an explicit error bound.

Keep the prior 16 worlds, tasks, guard, basis and deployment reserve.
Freeze candidate query policies from Exp 300's raw frontier (all menus
and penalties) plus its generic veto reference. Order by ascending
site and penalty, generic last, and retain the first occurrence of
each identical query map. All candidate policies take one extra
diagnostic read and use the public selective decoder.

Construct a fresh finite population by forcing either label on each
contiguous length-four window of every guarded sensor. Remove tables
in the guard and any Exp 299 or Exp 300 design, tuning or test bank.
Keep tables compatible with the guarded basis readings, deduplicated.
Separately stress flips of any pair of reserve positions of each
guarded sensor with the same exclusions and remove the entire fresh
population. Score this outside family descriptively.

One sensor table is one risk unit: a failure is any wrong answer
over the fixed 12 tasks and four reserve worlds. Coverage is total
correct answers over those task/world opportunities. For each of
16 splits (random.Random seeds 30100..30115), use a uniform random
sample of floor(3*N/4) distinct tables to tune and the disjoint
complement to audit. Select maximum tuning correct answers under
an upper confidence bound of 1/5 on the remaining failure rate.
Invert the lower hypergeometric tail at alpha=1/(20*M) for M distinct
policies, retaining possible totals K with P_K(X<=x)>alpha; subtract
the observed x errors and divide by remaining population size.
Ties use fewer tuning failures then first policy index. Include the
generic policy in candidates; if no candidate qualifies, abstain
without a diagnostic. Compare naive selection using tuning rate <=1/5
and the same tie rules, plus the frozen generic reference.

Hypothesis: no bounded split breaches the finite-population cap,
at least 12 of 16 choose a nonfallback policy, and bounded pooled
correct answers are at least half of generic across the holdouts.
Falsifier: any conjunct fails. INVALID if pools overlap previous
tables or each other, either outside pool is empty, split trace
fails its randomization check, or coverage masks/read budgets fail.
Bound is simultaneous over policies for one randomized split only;
these overlapping splits are descriptive repetitions, not independent.
The out-of-family pressure cannot inherit the tuning bound.
"""
