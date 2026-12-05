"""Exp 294 predeclaration. Joint-state panels under sparse cross-talk.

Use four binary motor facts, one binary probe, and a one-bit motor anchor.
A sensor is any homogeneous parity plus zero or one two-fact AND term
(XOR). All 16 parities x 7 interaction choices are both truth bank and
model class. The controller knows its task and selects one anchor before
deployment. Tasks are the 15 nonzero parities, four-way AND, and at least
three active facts. Evaluate the policy on the fixed reserve (0,3,5,6,9,10,12).
Certification includes all 16 worlds, including calibration states.

Every panel first observes basis states (1,2,4,8). The remaining three
observations are: repeated basis (1,2,4); detection (15 and two triples);
or separating (all three triples containing a specified center bit).
Pair each of four centers with each omission of one of its three
triples from the detector. This gives 12 matched panels per truth,
1344 paired cells, with repeat/paired designs weighted equally.
The exact known-sensor reference sees the true model at deployment but
still uses the same anchor and single probe. For the diagnostic only,
retain the separating panel after its first two ascending triples
(six observations in total).

Hypothesis: equal-cost separating panels improve safe decision coverage
by at least 1/17 over EACH comparator in the primary 1344 cells, with
zero reserve false claims in all arms. Also require every separating
version space to be a singleton and its coverage to equal the exact
known-sensor reference, and at least one nonsingleton detector. Falsifier:
any of these conjuncts fails. Otherwise POSITIVE. INVALID for missing
or duplicated cells, unequal primary budgets, reserve overlap, missing
truth in a fitted version, or a primary false mask outside its claims.
The six-observation diagnostic counts coverage gains before unique
sensor identification. Treat those gains as descriptive. The
guarantee is conditional on this supplied finite model class.
"""
