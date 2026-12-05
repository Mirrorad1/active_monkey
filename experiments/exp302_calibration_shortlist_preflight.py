"""Exp 302 predeclaration. Size a small policy library before risk selection.

Keep the Exp 301 sensor-level error unit, 20% cap, simultaneous 95%
finite-population bound, tasks, reserve and frozen library. Use the
entire Exp 301 population only as development. Always keep generic
in the shortlist, and add the non-generic policy with fewest
development sensor failures, then most correct answers, then earliest
archive index. The full reference retains all archive policies.
Design error rate is max(1/8, larger development failure fraction
of the two shortlisted policies).

Fresh population: from each guarded table force either label on
each contiguous window of length 5, 6 or 7, then flip one position
outside that window. Outside stress: flip one prospective diagnostic
site and two distinct reserve positions on a guarded table. Dedup,
exclude all guarded and earlier Exp 299/300/301 bank tables, require
guarded-compatible basis readings, and remove fresh population
members from stress. No fresh outcome enters the shortlist, rate,
or sample sizing.

Choose the smallest n from ceil(N/2) through floor(4N/5) for which
the two-policy upper bound passes the cap at ceil(n * design rate).
Report the full-library bound at the same n and count. If no n exists,
abort before scoring. For 16 paired splits use Random seeds 30200
through 30215 to sample n tuning tables without replacement. Choose
maximum tuning correct subject to the exact remaining-population
bound within each library, with Exp 301 tie and abstention rules.
Generic is a descriptive reference. Outside results inherit no bound.

Hypothesis: the sized shortlist deploys in at least 12 splits, in at
least four more splits than full, with no observed remaining-cap
breach, and strictly more pooled correct answers than full.
Falsifier: any failed conjunct. INVALID for bad bank separation,
missing or duplicate tables, missing choices or incorrect random
partitions, invalid masks or unequal diagnostic cost among deployed
policies. Repeated splits overlap and are descriptive repetitions.
"""
