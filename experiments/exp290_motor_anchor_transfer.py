"""Exp 290. Can a cheap decision-aware anchor rule transfer beyond the pilot?

Each of four new observation structures defines probe emissions in order
(scan first, wait first, wait after scan, scan after wait):
delayed=(a,0,b,a), parity=(a^b,0,b,a^b), gated=(a,a*b,b,a),
redundant=(a,a,a^b,a). Repeat probes leave the state and signal unchanged.
The two anchors reveal the actual destination of scan or wait from start,
respectively determined by balanced binary motor facts a and b. Priors over
00,01,10,11 are 2:2:2:2, 3:1:1:3, 1:3:3:1. Terminal utility is one for
correctly answering the task's Boolean target, zero otherwise. Targets are
a,b,a XOR b,a AND b. Task weights are 4:1:2:1, 1:4:1:2, 2:2:2:2.
Choose the anchor before the sampled task and world. Controllers see the
task before probing. Probe budgets are one and two. Oracle knows the world
and has the same budget. Enumerate all prior tickets exactly.

Fixed rule: score each anchor by Boolean influence (uniform truth-table
bit-flip frequency, averaged over tasks) times remaining anchor entropy
after probing. Remaining entropy is averaged over uniform fixed action
sequences at the budget, conditioning on each sequence's observation
history. No fitting or downstream value enters the rank. Equal-score
choices are uniform (absolute tolerance 1e-12).

Baselines: task-only influence, residual entropy alone, predictive information
(one bit minus residual entropy), fixed scan, fixed wait, uniform random.
Zero/full motor anchors are references. Controllers are exact for all arms.

Predeclared POSITIVE requires mean candidate success minus EACH of the six
baseline success rates >= 1/32 across all 72 equally weighted cells AND
strictly larger mean success than predictive information in at least 3 of
the 4 structures. Otherwise NEGATIVE. Differences in success equal reductions
in regret because the oracle is common. Instrument INVALID if cell coverage
is incomplete, an anchor fails to be a balanced one-bit motor fact, an arm or
oracle leaves [0,1], any arm exceeds the oracle or falls below zero anchor,
or the full anchor/known-world reference differs from 1. Constructed pilot
and unit tests are excluded. Outcomes describe this finite suite only.
"""
