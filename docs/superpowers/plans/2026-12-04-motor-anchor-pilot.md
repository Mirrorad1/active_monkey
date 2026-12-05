# Motor anchor pilot implementation plan

> **For agentic workers:** Use superpowers:executing-plans for inline execution.

**Goal:** Produce a reproducible CPU-only measurement instrument for the approved motor-anchor track.

**Architecture:** A standard-library Python runner enumerates exact finite beliefs and pairs of reachable states. A worktree-local checkpoint records evidence, review status, and the next rung.

**Tech stack:** Python standard library and pytest.

**Spec:** [Research charter](../specs/2026-12-04-motor-anchor-research-design.md)

## Scope and constraints

The 2026-12-04 approval delegates Codex-led scientific direction to this worktree's motor-anchor track. Apply the existing research protocol and validation rules. Use this block for the feasibility fixture and one detached review. Follow-up selector comparisons require their own frozen criteria and held-out families. The fixture contains constructed worlds with known answers. Record instrument checks and raw outputs separately from the numbered scientific log.

## Review focus

The inference can leak the true world by optimizing before aggregation. The equivalence check can confuse a finite search cutoff with equivalence. The oracle can get a different probe budget. The full anchor can be mistaken for the true model when worlds share a motor table. The receipt can accidentally include hidden judging information in online probe observations. The tests below distinguish these cases.

## Task 1. Exact instrument

- [x] Write `tests/test_motor_anchor_pilot.py` with literal predictions for all three fixture cases, horizons 0 through 3, shared motor tables, and a distinguishing sequence longer than one probe.
- [x] Run the tests and observe the red result for the absent `experiments.motor_anchor_pilot` module.
- [x] Implement the runner in `experiments/motor_anchor_pilot.py`. A world has deterministic probe transitions and emissions, a start state, and a motor table covering both probe and terminal actions. A terminal action reaches a success or failure state and ends the episode. Terminal outcomes are scored offline. Compute exact rational expected regret for zero and full motor anchors using the same probe budget as a known-world oracle. Use exhaustive reachable pair traversal for observation equivalence, independent of the decision horizon.
- [x] Run the focused checks and start the repository fast suite. The baseline was interrupted during a coalescence inventory test. Focused verification and the source commit are complete.

## Task 2. Replay and handoff

- [x] Capture a timed run as `experiments/outputs/motor_anchor_pilot.json` and rerun it once. Compare the receipt apart from timing.
- [x] Give a detached verifier the fixed expected criteria and raw values only. Record the scope of the review and discrepancies.
- [x] Write a checkpoint with the question, exact source revision, frozen plan and raw paths, timings, usage accounting, review and the next decision. Commit the evidence and checkpoint together.
