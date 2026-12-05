# Motor anchor research checkpoint

**Phase:** Development comparison complete. Next block freezes the held-out comparison.

**Question:** At a fixed information budget, which motor facts should an agent receive before it interacts with a partially observable world?

**Scope:** The user approved the [Codex-led charter](../superpowers/specs/2026-12-04-motor-anchor-research-design.md) on 2026-12-04. The [pilot plan](../superpowers/plans/2026-12-04-motor-anchor-pilot.md) records the scoped conductor assignment. This block used constructed cases with known answers. It has no numbered experiment or scientific verdict.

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

## Next block

Read the research inbox and prior art, then freeze a disjoint split for a transfer test. A selector that maximizes the same exact value used to score it on a known test family wins by construction. Fix any fitted parameters on development families and compare transfer on held-out task mixtures and observation structures. Include a baseline that picks the silent bit when one is available, a task-frequency baseline, both fixed anchors, the predictive baseline, and random. Add correlated or mixed terminal payoffs and probe-order constraints so these baselines can disagree. Freeze the loss definition, minimum margin, family aggregation, and probe budgets before confirmation. Cap the first complete local comparison at 30 minutes pending its timing probe.

A deterministic anchor fact `F = f(M)` reduces full-model entropy in expectation by exactly `I(M; F) = H(F)`. At equal entropy, whole-model entropy cannot rank these facts. Use a comparator that ranks predictive information about a frozen set of future observation histories under a fixed probe policy. Verify on the development set that it actually ranks some equally costly facts differently and that the selector can lose on held-out families. Preserve fixed and random anchors as additional comparators. This is a design constraint for the next block, derived from the entropy identity. This block checks the separation on constructed examples. Confirmatory transfer remains untested.

Resume here with one lead block. Keep the eventual independent review separate from design and coding. When a usage cap interrupts a block, save the current phase and evidence paths here and let already-authorized local computations finish within their wall-clock limit.
