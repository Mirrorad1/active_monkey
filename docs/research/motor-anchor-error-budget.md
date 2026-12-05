# An error bound needs a feasible evidence budget

Exp 301 freezes 23 distinct diagnostic policies and treats a sensor table as the risk unit. A table fails if a policy gives any wrong answer on the fixed task and reserve bank. A uniform random sample of 48 tables from a known finite population of 64 is used to select a policy. An exact upper bound for the remaining 16 tables controls for choosing among all 23 candidates. The bound uses the hypergeometric lower tail with a Bonferroni-adjusted tail probability of 1/460. [Exact Optimal Confidence Intervals for Hypergeometric Parameters](https://doi.org/10.1080/01621459.2014.966191)

## Feasibility before deployment

With zero observed failures, the probability of skipping all four failures in a 48-of-64 sample exceeds 1/460. Four failures therefore remain compatible with the confidence procedure, yielding an upper bound of 4/16 or 25% on the holdout. The target was 20%. Even perfect tuning data could never certify this design. That check was made after the run and is now a regression guard.

The feasibility check should use both zero failures and a plausible tuning failure count from development evidence. Increasing the labelled sample is discrete: when one more table is labelled, the holdout denominator shrinks, and the bound need not improve at every step. Candidate reduction affects the required confidence adjustment and the attainable policy set.

## Observed coverage and risk

The bounded selector abstains throughout. Naive tuning and a frozen generic reference both exceed the held-out cap in two of the sixteen splits. On a separate double-spike fault family they exceed the cap in every repetition. The guarantee applies to one uniform random split of the defined finite population, simultaneously over its frozen candidate library. The outside-family stress test and the repeated, overlapping splits have separate interpretations.

[Runner](../../experiments/exp301_calibration_error_budget.py) · [Raw splits and bounds](../../experiments/outputs/exp301.txt)
