# Motor anchors for decision-making under partial observability

Draft research charter. The proposed operating model delegates selection, design, implementation, and synthesis within this track to Codex. The scientific deliverable is a reproducible benchmark that shows which facts about an agent's own actions are worth supplying, plus a tested selection method if the evidence supports one.

## Research question

Exp 31 found that a particular joint learner failed to recover both its sensory and motor maps from random initialization. Exp 135 revisited collapse in a continuous substrate. The next question is what a limited motor anchor can buy: how much prior knowledge does an agent need to make good decisions, and when does that differ from what it needs to identify its world?

Start with small, partially observable worlds and a finite set of candidate models. An anchor is a correct fact about the shared motor model, supplied before interaction. Give each policy the same actions, observations, information budget for anchors, and finite experience budget. The learner receives the hypothesis class and task distribution. Exact inference within that class provides a reference for what can be learned from a given action history.

The candidate method chooses motor facts by their expected reduction in decision regret on a distribution of development tasks. Compare it with random anchors, equally budgeted anchors chosen to maximize reduction in model entropy, and a simple fixed anchor. Include zero-anchor and full-motor-map references. Match information budgets by using equally informative facts or charging their information content under the common prior. Evaluate on held-out world families and goals, and score expected decision regret against a controller that knows the true model and receives the same online observations. Track model ambiguity as a diagnostic. Keep the anchor selector blind to the sampled evaluation world and goal.

Use two exact sanity cases first. One pair of worlds has different latent structure but the same optimal action. The other pair initially looks the same but calls for a different action, and a legal probe can distinguish it. Add an equivalence case to check that the evaluator can detect when no permitted history distinguishes two models. Make the first scientific comparison falsifiable by freezing the effect size, families, horizons, and aggregation rule after the excluded feasibility pilot and before confirmation.

The intended contribution is the benchmark, its smallest informative examples, and a measure of when different anchor choices change downstream decisions. Active automata learning already studies distinguishing sequences, and Bayesian exploration already values information for decisions. Audit those and task-aware experimental design before claiming novelty. If the selector ties a simple baseline, publish the boundary and the reproducible negative internally. If it wins, test the smallest explanation on a fresh family before extending to the creature.

## Execution approach

Use bounded Codex sessions and local Python. Reuse the research protocol, the validation rules, and the repo's experiment log. The Claude-led loop remains an available execution mode under its existing routing. A persistent scheduler would make unattended starts easier, but it adds a dependency and a way to spend usage before the cost per useful run is known. The first pilot should establish whether a resume packet and one execution path suffice.

The proposed Codex-led route is a scoped change from the conductor assignment in `loop/ROUTING.md`. Record that scope before starting the pilot. Use a separate research branch/worktree and isolated output paths so that user work and concurrent experiments are protected. Follow the existing detached verification requirement before recording a scientific verdict. A verifier sees the frozen criteria and raw results, with no access to the lead session's interpretation.

Each work block reads the inbox and a short checkpoint, advances one rung, and saves enough state for a fresh session to continue. Store the current question, phase, source revision, frozen spec and output paths, measured runtime, verdict status, and the next command or decision. A completed local batch can wait for review without spending model usage. Keep staged work distinguishable from verified experiment entries. Before the canonical append, check experiment numbering against the current log and commit the script, raw output, and entry together.

## Usage and stops

For the first pilot, budget one Codex lead block and one detached review when raw results are ready. Run a timed local smoke test before any larger batch. Start with a proposed 30-minute wall-clock ceiling for the full local batch, then revise it before confirmation if the measured costs warrant it. Use `codex exec` with JSONL events when launching non-interactively, verify which usage fields are available, and keep observed model usage and CPU time in the checkpoint. A work-block cap is a limit on invocations. Account allowance is metered separately and may cover both ChatGPT and Codex.

Use the user's existing Codex allowance. An account limit, exhausted work-block budget, or unexpected paid fallback pauses hosted work at the saved phase. The local runner can finish a batch already authorized within its own budget. Avoid polling with an LLM. Consider a local wake mechanism only after a complete pilot establishes resumability and cost.

Codex chooses ordinary design and implementation details inside the charter. Stop a failed branch where the repo's falsifier and consult rules require it. The broader program can move to an already authorized, independent question. Escalate a material change of research scope, a higher spend budget, or release outside the repository.

## First milestone

Deliver a reproducible CPU-only fixture with exact inference, zero and full anchors, and a measured runtime receipt. Demonstrate one learnable ambiguity and one provable equivalence under the permitted actions. Use that instrument to set the first scientific comparison. Schedule recurring work only once the pilot can be stopped and resumed without losing results or changing the criteria.

## Sources

- [Experiment log](../../../EXPERIMENTS.md)
- [Research protocol](../../../loop/PROTOCOL.md)
- [Validation rules](../../../loop/VALIDATION.md)
- [Current routing](../../../loop/ROUTING.md)
- [Active Automata Learning with Adaptive Distinguishing Sequences](https://arxiv.org/abs/1902.01139)
- [Model-Based Bayesian Exploration](https://ai.stanford.edu/~nir/Papers/DFA1.pdf)
- [Codex CLI and integration options](https://developers.openai.com/blog/codex-as-a-platform)
- [ChatGPT and Codex usage limits](https://help.openai.com/en/articles/20001625-understanding-chatgpt-and-codex-usage-limits)
