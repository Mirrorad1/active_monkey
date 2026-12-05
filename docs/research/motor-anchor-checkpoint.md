# Motor anchor research checkpoint

[Final research status](#research-cycle-ended) · [Commit provenance](../../EXPERIMENTS.md#motor-anchor-provenance-addendum)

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

## Coverage certificates

[Exp 291](../../experiments/exp291_motor_anchor_coverage.py) audits all 36 pairs of three-bit parity probes with two budgets and two availability rules. Read the [raw enumeration](../../experiments/outputs/exp291.txt) and the [worked certificate](motor-anchor-coverage.md). All 5,184 exact planning values agree with the constructive certificates, and all 4,032 parity checks agree with the mask-span calculation. At two probes, lock leaves 9/36 families with a one-fact menu for all three coordinate tasks, 24/36 with a minimum of two facts, and 3/36 with a minimum of three. Open access shifts the counts to 21/36, 12/36 and 3/36. Pooling observations from mutually exclusive probes gives 165 false sufficiency claims under the two-probe lock and zero under open access.

Run `uv run --python .venv python -m experiments.exp291_motor_anchor_coverage`. The suite took about 0.31 seconds on one CPU process and made zero model calls. The replay matches apart from timing. The independent raw-only review is recorded in the experiment log.

## Partial calibration

[Exp 292](../../experiments/exp292_motor_anchor_calibration.py) extends the certificate to worlds and sensor models jointly. It deploys the same policy tree that earned the guarantee, including on reserve states absent from calibration. Within the supplied parity class, 1664 of 3456 tasks were certified with zero reserve-world failures. No calibration certified 1152 tasks. Each fixed anchor certified 768. Plug-in selection certified 2408 and failed on at least one reserve state for 605 claims.

Each version space retained two or four sensor models. Panels that completely identified one probe certified an average of five of nine tasks per cell. The panel that calibrated both probes only partially certified three, though it also used fewer calibration observations. On the descriptive scan flip at world 7, 336 of the 1664 flexible claims failed, all in the panel that fully calibrated scan. Changing the scan signal at only one of eight states cannot be represented by a parity mask. A nonzero change in a parity mask flips four states. This demonstrates the dependence of the guarantee on the supplied model class. [Version-space selective classification](https://jmlr.org/papers/volume11/el-yaniv10a/el-yaniv10a.pdf) The no-data comparator made fewer claims and survived this particular change.

The [raw receipt](../../experiments/outputs/exp292.txt) carries each model's calibration panel, inferred version space, and reserve failure masks. Two independent runs of the same code reproduced all recorded fields apart from timing. The retained run took about 0.17 seconds and made zero model calls.

## Equal-budget allocation

[Exp 293](../../experiments/exp293_motor_anchor_allocation.py) matches four calibration observations, the labelled-state multiset, and channel roles in 1536 paired cells. Concentrating coverage on one probe certifies 7680 of 13824 task-cells under parity, versus 4608 for splitting. Both are correct in-class on the reserve bank. Under the six single-channel cross-talk shifts, 4032 concentration claims fail one or more times, leaving 3648 usable claims. Split retains all 4608. The guard certifies 4608 under either allocation and survives all six shifts. Its retained-coverage gate fails, so the result is MIXED. See the [raw receipt](../../experiments/outputs/exp293.txt) and [coverage ceiling proof](motor-anchor-cross-talk.md).

The same-config rerun reproduced all recorded fields apart from timing. The retained run took about 0.29 seconds locally and made zero model calls. Reproduce with `uv run --python .venv python -m experiments.exp293_motor_anchor_allocation`.

## Joint-input calibration

[Exp 294](../../experiments/exp294_motor_anchor_joint_calibration.py) tests all 112 four-fact sensor functions across 12 equal-budget pairings. Three triples uniquely identify the sensor in every case with seven total observations. The detector and separating panels both certify 6036 of 22848 task-cells, compared with 5376 for repeated basis observations. All arms have zero reserve failures. The separating panel misses both required coverage margins, so the verdict is NEGATIVE. The diagnostic after two triples adds zero coverage beyond basis. See the [raw receipt](../../experiments/outputs/exp294.txt) and the [decision sufficiency proof](motor-anchor-joint-calibration.md).

A post-run exhaustive check confirms that four basis reads plus one all-input read already match the exact known-sensor coverage across all 112 functions and 17 tasks. In this bank, the existence of cross-talk determines whether the sensor can add useful decisions. Its specific location is immaterial. The run took about 0.12 seconds locally, made zero model calls, and reproduced the same fields apart from timing.

## Task-directed calibration

[Exp 295](../../experiments/exp295_motor_anchor_task_calibration.py) retains all 17 original tasks and adds 18 interaction-sensitive tasks over the same 112 sensor functions. Of 2016 pair-task cells, 156 support an exact policy. Detection certifies 18. Full identification, information-guided calibration, and task-directed calibration certify all 156 with zero reserve failures. On these 156 cases the adaptive methods use 1069 and 970 reads respectively, a task-directed saving of 33/52 reads per case. The original cohort has 503 exact-feasible cases and detection still matches exact coverage there. The [raw adaptive traces](../../experiments/outputs/exp295.txt) and [method note](motor-anchor-task-calibration.md) preserve both cohorts and the cost distribution.

The identical-config rerun matches apart from timing. The retained run took about 0.13 seconds locally and made zero model calls. Replay with `uv run --python .venv python -m experiments.exp295_motor_anchor_task_calibration`.

## Reusable command and transfer

The [finite calibration command](finite-calibration.md) ships a planner and a simulator with a shared calibration path. Commit 3461636 replays all 7840 adaptive traces from Exp 295 through the new core. The plan command takes only the supplied sensor family and prior observations. The simulator separately supplies the true outputs and checks errors on reserve states, including for sensors from outside the supplied class.

[Exp 296](../../experiments/exp296_calibration_limit_switch.py) uses 18 threshold-and-dropout sensors and 11 position tasks. Task-directed calibration certifies 71 of 198 cases, information-guided 68, fixed 69, and no adaptive reads 54. All legal reads also certify 71. Read totals are 366, 371, 594, 198 and 990 respectively. No arm has an in-class reserve error. A forced-high reading on an unqueried reserve position causes failures in 17 targeted certificates and 14 information certificates. The frozen coverage gain of three passes, and its narrow margin and sensor-class boundary remain material. See the [raw results](../../experiments/outputs/exp296.txt).

The retained CPU run took about 0.04 seconds and made zero model calls. Replay at the archived result commit `2b4363c983d0` matches apart from timing. The [provenance addendum](../../EXPERIMENTS.md#motor-anchor-provenance-addendum) records how the later planner changes the read trace. The command also reproduced a concrete transfer case with a three-read certificate and no reserve errors. The information arm spent the same three reads and abstained.

## Selective fault protection

[Exp 297](../../experiments/exp297_calibration_selective_guard.py) extends the positional sensor models with an early stuck-high read, a late stuck-low read, and both. These faults leave every calibration reading unchanged. On 3960 held-out world/scenario opportunities, the guarded full-task policy answers 1080 and the guarded selective policy answers 2346 on the identical fixed transcript. Adaptive selective answers 2392 while reducing total reads from 594 to 444 over 198 base cells. All guarded arms make zero errors in the supplied fault envelope. Nominal full has 58 errors. The [raw results](../../experiments/outputs/exp297.txt) and [method note](motor-anchor-selective-guard.md) retain the performance of the uncalibrated arm and the separate out-of-envelope results.

The adaptive method made 12 errors on 250 answers in the outside-class audit. Fixed selective made two on 231. These failures are part of the deployment boundary, and more answered worlds carry more exposure outside the supplied class. Same-config replay matches apart from timings. The retained local run took about 0.06 seconds and used zero model calls.

## Selective command integration

The [finite calibration command](finite-calibration.md) exposes partial decoders with `--selective`. It reports answerable model/world pairs and separates answer, abstention, and error lists on the reserve bank. The public API replays all 2376 modeled and 231 outside-envelope arm/scenario outcomes for the three selective Exp 297 arms. It matches exact decoders, calibration traces, and held-out masks. The default full-task mode also reproduces all 7840 frozen adaptive traces from Exp 295.

## One-read fault diagnostics

[Exp 298](../../experiments/exp298_calibration_fault_diagnostics.py) compares four one-read diagnostics under the same guarded sensor family. Task weighting and generic fault detection choose identical queries in all 2508 sensor-task cells. On window faults both veto 132 task-cells and incur 204 wrong reserve answers. The no-extra guarded arm has 312 wrong answers and retains 544 more correct answers. All guarded arms pass the in-class controls. The task-weighted rule fails its preregistered comparative gate.

None of the diagnostics detects a reserve-only spike. In a post-run trace comparison, 36 of 84 window faults share all legal readings with a guarded model. Even using every currently allowed query cannot veto those faults. The remaining 48 window tables have at least one separating legal trace with all queries available. The single-read generic rule detects 12. These counts concern vetoes and do not by themselves establish useful deployment coverage. The [raw receipt](../../experiments/outputs/exp298.txt) and [diagnostic note](motor-anchor-fault-diagnostics.md) retain both tradeoffs.

## Diagnostic access

[Exp 299](../../experiments/exp299_calibration_diagnostic_access.py) expands the position grid and keeps existing diagnostics and prospective sites separate from the common deployment bank. All four prospective sites tie at a design veto score of 208, so the frozen tie break chooses position 3. With one extra read, the expanded selector chooses the same existing position as the old selector in all 4032 cells. Both veto 624 window sensor-task cells and produce 24 wrong and 3796 correct reserve answers.

Position 3 makes 20 previously indistinguishable window faults distinguishable using the full legal trace. Forcing that read catches eight of those faults, while raising total window errors to 136 and raising correct answers to 4788. This separates the value of access from the value of a particular read allocation. The alternative sites give different held-out trace ceilings despite tying on the design score. See the [raw results](../../experiments/outputs/exp299.txt) and [access note](motor-anchor-diagnostic-access.md).

## Layout and policy frontiers

[Exp 300](../../experiments/exp300_calibration_layout_frontier.py) selected layout on 720 design faults, tuned policy error weights on 416 disjoint calibration faults, and scored the reserve bank on 152 window and 40 spike tables. Position 7 reduced complete-access ambiguity from 40 to 16 window tables. The selected one-read policy produced 4522 correct and 200 wrong window answers. The matched existing policy produced 4464 correct and 188 wrong. The generic veto reference produced 2876 correct and 20 wrong. In-class errors were zero. The safety gate failed. See the [raw frontier and outcomes](../../experiments/outputs/exp300.txt) and [decision-cost analysis](motor-anchor-layout-frontier.md).

A repeated run matched apart from timings. The local batch took about 0.38 seconds and used zero model calls. The three stages stayed disjoint by sensor truth table. Design scores use even positions, and the deployment result uses the odd reserve positions.

## Explicit finite-population error cap

[Exp 301](../../experiments/exp301_calibration_error_budget.py) applied an exact one-sided error bound to 23 frozen policies on 16 randomized splits of 64 fresh sensor tables. All bounded splits abstain. Naive selection and the generic reference each breach the 20% cap in two splits. On a separate 28-table fault family, each breaches it in every repetition. A failure is a sensor table with any wrong answer across the fixed tasks and reserve worlds. The outside result is descriptive. See the [raw outcomes](../../experiments/outputs/exp301.txt) and [risk-bound note](motor-anchor-error-budget.md).

The post-run feasibility check explains why this split cannot qualify: with 48 tuning tables and 16 held out, even zero tuning failures leaves an upper allowance of four held-out failures, or 25%. Actual tuning errors raise the bound further. The replicate run matches apart from timings. The batch took about 0.07 seconds locally with zero model calls.

## Sample-sized shortlist

[Exp 302](../../experiments/exp302_calibration_shortlist_preflight.py) preselects two policies using only Exp 301. The preflight sizes 269 tuning tables from 538 fresh faults. At 34 projected failures the two-policy upper allowance is 51 of 269 and the full-library allowance is 60, compared with the 20% cap. Actual tuning failures are lower than projected. Across 16 paired splits, shortlist deploys 16 times and full deploys 15, below the required four-split gain. Neither breaches the same-family held-out cap.

The shortlist produces 121829 correct answers across pooled repetitions, versus 103866 for the full library. The shortlist selects the same policy every time and that policy breaches the cap on the disjoint stress family. Raw scores and split selections are in [Exp 302's receipt](../../experiments/outputs/exp302.txt). The [method note](motor-anchor-shortlist-preflight.md) distinguishes cap feasibility, the measured comparative gate, and stress transfer.

## Evidence for two fault families

[Exp 303](../../experiments/exp303_calibration_family_caps.py) freezes two one-read query maps and one masked variant of each. A mask withholds a specific task and reserve position when the basis readings and diagnostic signal match a development error. The targeted mask withholds four such answers, all at position 9. On the full fresh window, spike and stress banks, it removes 172, 310 and 262 wrong answers from the targeted map and preserves every observed correct answer. [Raw outcomes and partitions](../../experiments/outputs/exp303.txt).

Each of the 16 paired splits samples 564 of 1128 window tables and 498 of 996 spike tables. Joint selection chooses the masked targeted policy every time. It has no held-out cap breaches. The total of 498880 correct answers exceeds generic's 372188 by 34.0%, with a gain in both families. The second cap excludes the unmasked policies in every split. The window-only ablation still chooses the same masked policy. The disjoint 592-table stress bank has zero observed failures for the selected policy. The 95% simultaneous bound applies per split to the declared banks. Stress and repetition counts are descriptive. The retained run takes 1.19 seconds locally and the replay matches apart from timing.

The statistical framing follows established simultaneous risk control. This experiment uses exact hypergeometric bounds for finite sensor populations and fixed answer suppression on observable transcripts. [Learn Then Test, Section 2.4](https://arxiv.org/abs/2110.01052).

## Exact support and the anchor-only ceiling

[Exp 304](../../experiments/exp304_calibration_support_certificate.py) checks both reserve sensor values for each diagnostic transcript. Both are possible because the diagnostic and basis sites are disjoint from reserve and the support includes every completion. The exact position-aware mask reproduces Exp 303's four learned exclusions. A mask on the original decoder entries can run without the position input. It makes zero errors across all 12288 compatible tables and keeps 213906 of the learned arm's 216677 correct answers on the 7260-table untouched complement. The retained local run took about 0.95 seconds and used zero model calls. [Raw exhaustive counts and compiled policies](../../experiments/outputs/exp304.txt).

For a fixed transcript and choice of anchor, consider two reserve worlds with the same anchor bit and different target labels. Either world can have either sensor bit, so for each sensor bit there is a compatible world where each answer would be wrong. The decoder must abstain on both. A unanimous anchor group can be answered directly. This bounds no-position zero-error coverage for any policy with one bit from the supplied anchor menu and diagnostics restricted to non-reserve sites. The anchor-only control chooses the anchor with the most unanimous positions for each task. It attains the ceiling of 36 of 48 decisions per table and answers 261360 times on the untouched complement, with zero errors and no calibration reads.

The [support-filter helper](../../active_loop/calibration_support.py) accepts masks of worlds where zero and one are possible. It returns the unsafe positions for a position-aware filter and the safe decoder for the original inputs. This is an application of checking all states consistent with an observation, as in [noise-free selective classification](https://jmlr.org/papers/volume11/el-yaniv10a/el-yaniv10a.pdf) and [collecting semantics](https://cs.nyu.edu/~pcousot/COUSOTpapers/POPL77.shtml).

## Polarity and diagnostic budget

[Exp 305](../../experiments/exp305_calibration_polarity_support.py) varies how a latent sensor polarity is encoded in the non-reserve readings. Site 7 reveals it in the direct family. Sites 7 and 11 together reveal it in the parity family. The paired sensors have identical reserve bits and can differ only at site 7. Each supplied support contains 1536 tables and the full-support marginals match. The 811 fresh pairs exclude the designated earlier fault banks on both sides. Both truth tables were in Exp 304's exhaustive audit, which did not use these paired laws.

The direct singleton increases correct coverage from 29196 to 35660 on the fresh bank. In the parity family every singleton leaves both polarities possible, including when the singleton reads site 7 or 11. That limit ties anchor-only at 29196. The matched two-site decoder gives 35660 and matches the direct singleton on every fresh pair. The recorded collision for the interval task gives the same observed input at positions 1 and 5 despite opposite target labels. All within-family policies produce zero errors on both full supports. The direct singleton produces 2628 wrong answers on the parity twins. [Raw paired results](../../experiments/outputs/exp305.txt).

The XOR construction is the standard case where two observations together contain information absent from each alone. This experiment traces its consequence for exact decision coverage under matched sensor and diagnostic marginals. [Williams and Beer](https://arxiv.org/abs/1004.2515).

## Safe early stopping when the law is unknown

[Exp 306](../../experiments/exp306_calibration_unknown_polarity.py) compiles a single safe controller over the union of the direct and parity laws. Site 11 tells the controller whether these laws agree about the relationship between site 7 and polarity. If site 11 reads zero, both laws agree and site 7 can help. If it reads one, the two polarities remain possible even given every legal calibration reading. An explicit collision gives the same full calibration transcript and reserve input for an interval task with opposite correct answers.

The adaptive controller reads site 11 first and skips site 7 on the ambiguous branch. It matches the fixed pair's answer masks at zero observed errors across both full supports. On each 811-pair confirmation side it gives 33383 correct answers, versus 29196 for the best singleton and 35660 for the known-law oracle. It uses 16128 extra diagnostic reads versus 19464 for the fixed pair, a saving of 3336 extra reads or 17.1%. The larger complete population gives 25% fewer extra reads under its balanced first-bit distribution. Basis and reserve costs are separate. The retained run took about 0.74 seconds on local CPU. [Raw outcomes and witness](../../experiments/outputs/exp306.txt).

## Research cycle ended

The user asked to end after Exp 306. The final paired results, exact guard implementation, and bounded CPU replays are archived on this research branch.
