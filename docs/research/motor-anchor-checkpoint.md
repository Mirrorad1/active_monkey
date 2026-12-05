# Motor anchor research checkpoint

**Phase:** Exp 290 complete. The product rule failed its transfer gate.

**Question:** At a fixed information budget, which motor facts should an agent receive before it interacts with a partially observable world?

**Scope:** The user approved the [Codex-led charter](../superpowers/specs/2026-12-04-motor-anchor-research-design.md) on 2026-12-04. The [pilot plan](../superpowers/plans/2026-12-04-motor-anchor-pilot.md) records the scoped conductor assignment. The original pilot and development cases are excluded from the Exp 290 verdict.

## Evidence and replay

- Branch `codex/motor-anchor-pilot`. Executed source revision `2da1f8bbb619e65f05f587b4de0c68bc75ac555f`.
- [Runner](../../experiments/motor_anchor_pilot.py) and [raw receipt](../../experiments/outputs/motor_anchor_pilot.json). Exact rational utilities at four probe budgets for three world pairs. The two timed runs matched on every recorded field apart from CPU and wall time. The retained run measured about 0.48 milliseconds of inference and audit time on the local CPU, excluding interpreter startup.
- A detached verifier saw only the fixed checks, raw tables, and numeric output. It independently recomputed all the reported values, regrets, and probe witnesses. For the equivalent pair it verified that scan toggles the product state between `(0,0)` and `(1,0)`, wait leaves either pair unchanged, and both actions emit the same observation in both worlds. This certifies the hand-calculated reference values, with source and test coverage checked separately.
- One lead block and one detached review used the current Codex session. The session did not expose a per-block token debit. Python used zero model calls. The pilot and nearby protocol checks passed 38 tests with one deselection. The separate pre-change repository baseline was interrupted after 10m28s in coalescence inventory work, with 138 passed, one skipped, 31 deselected, and no failure reported before interruption.

From a checkout with the project environment, replay and test using:

```sh
uv run --python .venv python -m experiments.motor_anchor_pilot
uv run --python .venv python -m pytest tests/test_motor_anchor_pilot.py
```

A fresh managed worktree can use the established environment with `UV_NO_CACHE=1 UV_PROJECT_ENVIRONMENT=/Users/mirro/Projects/active-loop/.venv PYTHONPATH=. uv run --no-sync --python /Users/mirro/Projects/active-loop/.venv python -B -m experiments.motor_anchor_pilot`. The cache flag avoids the read-only shared uv cache, and `--no-sync` protects the established environment.

## Development comparison

The [development plan](motor-anchor-development-plan.md), [runner](../../experiments/motor_anchor_development.py), and [raw receipt](../../experiments/outputs/motor_anchor_development.json) cover three constructed world families and nine family/budget cells. Each fact reveals one bit. With only scan visible and one probe, the decision selector chooses the silent fact and succeeds with probability 1, compared with 7/8 for predictive and no-anchor, and 15/16 for random. Swapping visibility changes predictive success to 5/8 and random success to 13/16 while the decision selector remains at 1. When both probes expose their bits, zero-anchor also reaches 1 with one probe. With zero probes, the decision selector instead picks the fact relevant to the more common task.

Two local receipts matched apart from timing. The retained run measured about 2.5 milliseconds wall time excluding startup, with zero model calls. The focused and protocol checks passed 45 tests with one deselection. A single lead block ran these constructed checks. No numbered scientific verdict or detached review was recorded.

## Held-out comparison

[Exp 290](../../EXPERIMENTS.md) used a fixed rule that multiplied task influence by residual anchor uncertainty. The [frozen predeclaration](../../experiments/exp290_motor_anchor_transfer.py) was committed as bb1dfd4. The [raw results](../../experiments/outputs/exp290.txt) cover 72 cells. Detached verification passed the instrument gates and reproduced the negative verdict. Candidate success was 2297/2304, predictive success was 541/576, and the fixed wait and residual-only arms both scored 1. Candidate gains over predictive appeared in 3 of 4 structures. Four of the six required comparator margins missed 1/32. The two candidate losses were correlated delayed-probe cells in the scan-heavy task mixture. Giving the agent the wait fact and letting it scan solved both cells.

All arms reached 1 at two probes, so the comparative signal comes from the one-probe budget. The full retained run took about 44 ms and the second run matched apart from timing. The lead and detached verifier used separate model contexts. The simulations made zero model calls. Reproduce with `uv run --python .venv python -m experiments.exp290_motor_anchor_transfer`.

## Next block

Retire the tested product selector. Investigate the benchmark boundary as a separate question. An anchor is sufficient for a finite family if the agent can select an oracle-optimal terminal action on every remaining belief branch. The follow-up will test when one fixed motor fact suffices across all tasks and when different tasks need incompatible facts. Require families that exchange the roles of the actions and a probe constraint that leaves some ambiguity even at the longer budget. Include both fixed-action baselines and a simple coverage-based reference. Keep Exp 290 outcomes and post-hoc diagnostics separate from fresh evaluation.

Resume here with one lead block and reserve detached review for a new scientific result. Successive sessions have reproduced results, receipts, and checkpoints. Recurring scheduling is pending.
