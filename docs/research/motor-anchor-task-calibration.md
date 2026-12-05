# Calibrate until the decision is certified

Exp 294 showed that detecting cross-talk was enough for its original tasks. Exp 295 keeps those tasks and adds pair conjunctions, alone and combined with a parity bit. These tasks expose a decision cost when the interaction's identity is unknown.

| Cohort and arm | Certified cases | Reads per exact-feasible case |
| --- | ---: | ---: |
| Pair tasks, detection | 18 of 156 | 5 |
| Pair tasks, full identification | 156 of 156 | 7 |
| Pair tasks, information-guided | 156 of 156 | 6.85 |
| Pair tasks, task-directed | 156 of 156 | 6.22 |
| Original tasks, detection | 503 of 503 | 5 |

All arms receive the same known task, anchor options, and feasible calibration inputs. The two adaptive arms share a stopping rule. They stop when a decision policy is correct across the surviving sensor models or when every surviving model is individually incapable of supporting the task.

At a belief and remaining read budget, the task-directed recurrence evaluates each query and sums two child totals. One total counts sensor hypotheses on which a decision can be certified. The other accumulates read cost. It maximizes coverage first and then minimizes reads under the uniform hypothesis weights. The information baseline selects the most balanced partition at each step. This is exact finite decision-directed experiment design, with established antecedents in active learning. [Near-Optimal Bayesian Active Learning](https://www.cs.cmu.edu/~dgolovin/papers/nips10.pdf#page=2)

The saving is an aggregate. In 156 feasible pair cases the task-directed arm uses fewer reads in 95, ties in 59, and uses one extra read in two. For the AND of facts one and two, one clean model is resolved by the task-directed all-input read after the basis panel. The information baseline takes three extra reads on the same model. On a different pair sensor the task-directed tree takes three while the information baseline takes two. The exact task bank, sensor class, legal inputs, and priors delimit this result.

[Runner](../../experiments/exp295_motor_anchor_task_calibration.py) · [Raw decision and query traces](../../experiments/outputs/exp295.txt)
