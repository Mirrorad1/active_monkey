# Motor anchor research checkpoint

**Phase:** Excluded feasibility pilot complete. Next block designs the anchor-selector comparison.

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

## Next block

Read the research inbox and prior art, then build a development-only set of finite world families with two or more equally informative motor facts. Vary whether observations reveal differences that matter to a later choice. Before confirmation, freeze a disjoint family split, development task distribution, probe budgets, effect size, and a strongest-baseline comparison. Cap the first complete local comparison at 30 minutes pending its timing probe.

A deterministic anchor fact `F = f(M)` reduces full-model entropy in expectation by exactly `I(M; F) = H(F)`. At equal entropy, whole-model entropy cannot rank these facts. Use a comparator that ranks predictive information about a frozen set of future observation histories under a fixed probe policy. Verify on the development set that it actually ranks some equally costly facts differently and that the selector can lose on held-out families. Preserve fixed and random anchors as additional comparators. This is a design constraint for the next block, derived from the entropy identity. The pilot did not evaluate any selector.

Resume here with one lead block. Keep the eventual independent review separate from design and coding. When a usage cap interrupts a block, save the current phase and evidence paths here and let already-authorized local computations finish within their wall-clock limit.
