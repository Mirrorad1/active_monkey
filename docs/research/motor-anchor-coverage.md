# When one motor fact is enough

The coverage certificate checks a task against the beliefs the agent can actually reach. Given an anchor outcome, start with all compatible worlds. A leaf is certified if its worlds agree on the best answer. Otherwise a probe is certified when each reachable result leads to a certified child within the remaining budget. Induction on the budget gives the zero-error criterion for the binary tasks here. For a uniform, finite set of worlds with a positive probability on each, exact success of one requires correctness in every world, so exact value gives an independent check.

## A worked case

Let the hidden facts be A, B, and C. The two probes reveal A and B. Supply C as the anchor and ask for A XOR B.

- With open access, first scan A and then read B. After A=0, answer B. After A=1, answer the opposite of B. The runner emits this decision tree for either value of C.
- With locked access, choosing A leaves both values of B possible and choosing B leaves both values of A possible. A later probe only returns the first observation. Both legal first actions leave incompatible answers. The exact score is 4/8 at two steps.
- If the task is to report an individual coordinate instead, C is a universal anchor for this probe pair. A and B can each be recovered on demand. A probe that reveals only A, paired with a constant probe, gives a contrasting family. A and B are answerable with anchor B, and A and C are answerable with anchor C. The minimum menu contains both facts.

A menu describes the set of facts from which a task-informed supplier can pick one. The task is known to the controller before probes. A universal anchor is the one-element menu that covers all tasks before the task is known to the supplier.

## Parity check

For a parity target, an observation fixes a linear equation over the binary facts. A branch leaves a coset of the nullspace of its observed masks. The target is constant on that branch exactly when its mask belongs to the row span. With locked probes, only the anchor and one probe mask can enter that span. Access during a decision depends on the legal probe sequence even when a dataset contains results from both experiments. This reasoning uses elementary linear algebra and standard statistical decision sufficiency. The contribution is its concrete motor-anchor audit and a benchmark that exercises universal, incompatible, and pooled-information cases. [Blackwell, Equivalent Comparisons of Experiments](https://doi.org/10.1214/aoms/1177729032)

[Runner](../../experiments/exp291_motor_anchor_coverage.py) · [Raw enumeration](../../experiments/outputs/exp291.txt)
