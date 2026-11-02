# Small LLM Good-View Training Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver a reproducible local comparison of ordinary SmolLM2-135M fine-tuning
and same-event auxiliary representation training, with saved models and honest metrics.

**Architecture:** A deterministic observable-history simulator produces paired text
views and private audit records. One causal-LM runner changes only the auxiliary
pairing objective across trained arms; a read-only evaluator scores predictions,
generation, representations and language retention from immutable checkpoints.

**Tech Stack:** Python, PyTorch, Transformers, safetensors, NumPy, pytest; CPU reference
and hardware-gated MPS/CUDA. New dependencies are an optional `llm-study` group.

**Spec:** `docs/superpowers/specs/2026-11-02-small-llm-good-views.md` (read with this plan).

## Global Constraints

- Planning only; implementation, downloads and training begin on a later instruction.
- Run Python from repo root via `uv run --python .venv ...`.
- Preserve FROZEN, creature state, historical EXPERIMENTS entries, other plans and
  unrelated working changes. Keep all new scientific code under experiments/.
- Four arms: original, ntp, same_event, same_observation; three arms train from the
  identical pinned SmolLM2-135M base checkpoint, full parameters, float32.
- 10,000 training events, two views/event, max 256 tokens; actual batch 8 events;
  projector hidden→128→32; auxiliary dropout 0.10; hybrid λ=0.1; two epochs/2,500 updates.
- No hidden metadata in model inputs; no test-set model/config/checkpoint selection.
- 15-minute model smoke, 2-hour development, proposed 8-hour confirmation ceiling;
  confirm only after timing, memory, disk and conductor/protocol gates.
- Research design/verdict ownership follows loop/ROUTING.md; independent verification
  is mandatory for scientific results. No experiment number is assigned in this plan.
- No automatic LoRA, model-size change, extra sweep, publication or follow-up study.

## Review Focus

1. An answer/hidden rule enters pooled features or a split leaks related worlds:
   Task 1 split audits and Task 2 prefix-causality tests must catch it.
2. A model scores better only through the projector, or a constant embedding wins
   retrieval ties: Tasks 2 and 3 test backbone gradients and degenerate retrieval.
3. Padding, multi-token candidates or long examples bias scores: Tasks 1 and 3
   reject truncation and test full-continuation scoring and padding invariance.
4. Auxiliary passes change data order or inflate training exposure: Task 4 tests
   purpose-separated RNGs and exact per-arm budget ledgers.
5. Resume, interrupted writes or accelerator fallback silently change the run:
   Task 4 checks complete manifests, CPU parity and explicit device recording.

## Task 0 — Freeze workspace, dependencies and contracts

**Files:** create `experiments/small_llm_views/{__init__.py,contracts.py,config.json,README.md}`;
create `tests/test_small_llm_views_contracts.py`; later modify only the optional
dependency group in `pyproject.toml` and corresponding `uv.lock` entries.

**Interfaces:** frozen `LearnerExample(event_id: str, world_id: str, view_a: str,
view_b: str, answer: str)`; separate `AuditRecord` containing simulator truth/split;
`StudyConfig` with the spec's exact defaults; `validate_config(config) -> None`.
IDs are loader-only keys and never rendered. A training example may contain its
observed target; only the collator may append it after the prompt boundary.

- [ ] Re-read RESUME, applicable instructions, FROZEN and the linked spec; inspect
  current changes and hooks. Reuse a suitable checkout on a codex/ branch; use an
  isolated managed worktree if implementation would interfere with current work.
  The inspected post-commit hook pushes on main only; recheck before committing.
- [ ] Add failing contract tests: unknown arm, batch<2, changed confirmation seed
  namespace, unsupported dtype, hidden audit keys, and answers outside the two labels
  are rejected; valid defaults preserve batch=8/max_tokens=256/epochs=2/λ=0.1.
- [ ] Implement contracts/config validation; record the spec SHA in config.
- [ ] Resolve the optional dependencies with an exact lock and test existing imports;
  disclose any conflicting resolution before installing. Do not update everything.
- [ ] Run `uv run --python .venv pytest tests/test_small_llm_views_contracts.py -q`.
  Commit only scoped implementation/test/dependency paths after the checks pass.

## Task 1 — Build data generation and leakage audits

**Files:** create `experiments/small_llm_views/{world.py,render.py,dataset.py}`;
create `tests/test_small_llm_views_data.py`.

**Interfaces:** `generate_split(seed: int, split: str, worlds: int, events_per_world: int)
-> tuple[list[LearnerExample], list[AuditRecord]]`; `audit_splits(splits: dict) -> dict`;
`tokenize_example(example, tokenizer, max_tokens: int) -> TokenizedExample`.
Define TokenizedExample with the two full token sequences, prompt lengths, answer
token IDs, attention masks and loader IDs; no audit fields.

- [ ] Add failing tests for XOR/complement semantics, balanced labels and queried
  action strata, identical public facts across views, deterministic output, and
  disjoint world IDs/name tuples/records across splits. Require all sibling queries
  and views to share their world's split.
- [ ] Implement the generator/renderers exactly as specified; keep withheld
  grammar and private metadata out of the training API. Store generator versions,
  rejection counts and content hashes. Templates are supplied, not emergent language.
- [ ] Test answer-boundary tokenization with multi-token labels, padding and a
  >256-token example. The long example raises and is counted, never truncated.
  Test that changing private metadata cannot change already-rendered model inputs.
- [ ] Run `uv run --python .venv pytest tests/test_small_llm_views_data.py -q`.
  Commit the generator and its tests; do not create confirmation outputs yet.

## Task 2 — Implement the causal model and hybrid loss

**Files:** create `experiments/small_llm_views/{model.py,losses.py}`;
create `tests/test_small_llm_views_model.py` and `tests/test_small_llm_views_losses.py`.

**Interfaces:** `load_backbone(model_id: str, revision: str, device: str) -> ViewLM`;
`make_tiny_model(seed: int) -> ViewLM` (offline test fixture);
`pool_prompt(model: ViewLM, batch, embedding_dropout: float, rng) -> Tensor`;
`auxiliary_loss(z1: Tensor, z2: Tensor) -> dict[str, Tensor]` with keys I,V,C,total;
`training_loss(model, batch, arm: str, rngs: dict) -> tuple[Tensor, dict]`.
ViewLM owns the causal LM and projector; it exposes the backbone for normal generation.

- [ ] With a tiny randomly initialized Llama configuration, add failing tests:
  editing answer/future tokens leaves prefix features unchanged; padding leaves
  pooled features unchanged; causal CE matches a hand-computed shifted-token fixture.
- [ ] Implement full/auxiliary forwards, the final prompt-token pool, the exact
  hidden→128→32 projector and prompt-only embedding dropout. Keep CE uncorrupted.
- [ ] Add analytic loss fixtures: identical Z gives I=0; constant Z yields a
  positive variance penalty; off-diagonal covariance changes C as specified;
  batch<2 and nonfinite values raise. Check the epsilon and unbiased denominators.
- [ ] Test nonzero auxiliary gradients in a backbone parameter for a nondegenerate
  fixture with CE disabled; test normal generation works without the projector.
  λ=0 must reproduce the plain CE gradient, even with auxiliary forwards executed.
- [ ] Run `uv run --python .venv pytest tests/test_small_llm_views_model.py tests/test_small_llm_views_losses.py -q`.
  Commit after passing. These are instrument tests, not evidence for the hypothesis.

## Task 3 — Implement held-out evaluation and independent grading

**Files:** create `experiments/small_llm_views/{evaluate.py,grade.py}`;
create `tests/test_small_llm_views_evaluate.py` and `tests/test_small_llm_views_grade.py`.

**Interfaces:** `score_examples(model, examples, tokenizer) -> list[dict]`;
`language_nll(model, windows, tokenizer) -> dict`; `representation_metrics(pairs) -> dict`;
`grade(raw_records: list[dict], frozen_config: dict) -> dict`.
Raw rows include seed/arm/event/world/renderer IDs, target, both candidate log scores,
generated text, token counts and checkpoint hash. Metrics never update a model.

- [ ] Add scoring tests for multi-token alternatives, exact ties (wrong), invalid
  greedy output (wrong), candidate probabilities, Brier, and token-weighted language
  NLL. Assert evaluation leaves model/optimizer/training RNG state unchanged.
- [ ] Implement both familiar/reserved-renderer evaluation, eight-token greedy
  generation, backbone/projector diagnostics and the pinned WikiText windows.
  Test constant features cannot inflate retrieval; no score-based example filtering.
- [ ] Write grading fixtures: 6/8 SAME blocks satisfying every conjunct pass;
  disjoint sets of six do not; a 0.029 accuracy gain fails; a 0.101 NLL increase
  fails; missing seeds are incomplete, not dropped; collapse with finite scores
  remains a valid negative. Use literal proposed thresholds from the spec.
- [ ] Run `uv run --python .venv pytest tests/test_small_llm_views_evaluate.py tests/test_small_llm_views_grade.py -q`.
  Commit the independent arithmetic path separately from training machinery.

## Task 4 — Add bounded training, checkpointing and artifact export

**Files:** create `experiments/small_llm_views/{train.py,artifacts.py,run.py}`;
create `tests/test_small_llm_views_training.py` and `tests/test_small_llm_views_artifacts.py`.

**Interfaces:** `train_run(config: StudyConfig, arm: str, seed: int, output: Path) -> Path`;
`save_checkpoint(state: TrainState, path: Path) -> Path`;
`load_checkpoint(path: Path, device: str) -> TrainState`;
`export_model(checkpoint: Path, output: Path) -> Path`;
`preflight(config: StudyConfig, output: Path) -> dict`.
TrainState includes model, projector, Adam moments/steps, scheduler, data cursor,
per-purpose RNG states, epoch, presentation counters and budget ledgers.

- [ ] Test paired arms consume identical event/text/order hashes and CE tokens;
  auxiliary RNG draws never affect shuffling. Pin all optimizer/schedule parameters
  and verify 10,000/8×2=2,500 updates with no dropped training examples.
- [ ] Implement one-accelerator-at-a-time execution, explicit device selection,
  timing/memory/disk projection and stage caps. Test a cap writes an incomplete
  checkpoint and returns before starting another run; no silent backend fallback.
- [ ] Store weights/projector in safetensors; optimizer tensor states and RNG arrays
  in safe array formats, with explicit JSON metadata and SHA-256 manifest. No pickle
  loading of untrusted state. Atomically complete immutable checkpoint directories;
  reject wrong hashes, missing tensors, path overwrite and incompatible configuration.
- [ ] Test uninterrupted CPU updates against save/resume on the tiny model, including
  exact next batch, optimizer and RNG. Verify portable export/load prediction parity.
  For an accelerator, record observed tolerance rather than promising bit identity.
- [ ] Add CLI subcommands `preflight`, `smoke`, `dev`, `confirm`, `resume`, `export`,
  `evaluate`, `report`. All accept `--config` and `--output` where applicable;
  checkpoint commands take `--checkpoint`. Confirm requires `--freeze MANIFEST`,
  disjoint namespaces, completed preflight and unchanged code/config/data hashes.
- [ ] Run `uv run --python .venv pytest tests/test_small_llm_views_training.py tests/test_small_llm_views_artifacts.py -q`.
  Commit scoped files. Do not include downloaded upstream weights in source commits.

## Task 5 — Integrate, benchmark and freeze the research packet

**Files:** update `experiments/small_llm_views/README.md`; create stage artifacts under
`experiments/outputs/small_llm_views/`. Numbered wrapper/logs remain conductor-owned.

- [ ] Run all focused tests and relevant existing checks; inspect leakage, backbone
  gradients, budget accounting and resume behavior against the five review risks.
- [ ] Benchmark the actual pinned model with `uv run --python .venv python -m
  experiments.small_llm_views.run preflight --config experiments/small_llm_views/config.json
  --output experiments/outputs/small_llm_views/preflight` (join the wrapped command).
  Record download/startup time separately and confirm model weights really change.
- [ ] Run actual-model smoke, then two full development blocks only if projected
  cost fits. Mark partial/failed development honestly. Assess task saturation/floor,
  λ stability, retention, memory and storage; any redesign is dated and disclosed.
- [ ] Resolve Git LFS or another explicitly agreed versioned model-storage approach
  before long runs; keep compact raw records/manifests in ordinary git. No uploads.
- [ ] Freeze code/config/upstream/data revisions, named RNG namespaces, generated
  split hashes, final-checkpoint rule, all thresholds and projected 24-run budget.
  Derive development seeds from `small-llm-views-v1/dev/{0,1}` and confirmation from
  `small-llm-views-v1/confirm/{0..7}` using the first 8 SHA-256 bytes as unsigned
  little-endian integers. Substreams hash the block key plus a purpose string.
  Check collisions/reuse and freeze exact integer values before training.
- [ ] Deliver a smoke model/export, measured estimate and frozen proposed packet.
  The designated research conductor ratifies it before the numbered campaign.
  An unlearnable development task blocks this version; no searching confirmation.

## Task 6 — Execute confirmation, verify and deliver

**Files:** reserve `experiments/expNN_small_llm_good_views.py` at execution; create
raw output and model manifests under experiments/; append research records only
after independent verification, in the same atomic experiment commit.

- [ ] Execute the frozen 8 paired blocks within the measured cap; original is
  evaluated per block but never trained. Preserve every run, including negatives.
- [ ] Have a fresh independent verifier recompute the endpoint and every conjunct
  from frozen criteria/raw records, without trusting printed verdicts. Follow
  ROUTING, and disclose any bootstrap exposure rather than claiming strict blinding.
- [ ] Conductor adjudicates scientific claims and caveats. Commit script, helpers,
  tests, raw outputs, frozen manifest, versioned model references and append-only
  log/site updates together. Run required iteration/site checks before committing.
- [ ] Deliver the comparison table, per-seed scores, learning curves, trained
  checkpoints, reproducible export/evaluate/resume commands and a fixed prompt set
  showing original/NTP/hybrid outputs. Label selected examples illustrative; report
  complete numerical results. No UI/web server is required for this first delivery.
- [ ] Stop at the verdict. Propose revision A→B→A or 360M only as a separately
  predeclared follow-up; a negative does not license automatic tuning.

## Continuation handoff

> Implement Tasks 0–5 of docs/superpowers/plans/2026-11-02-small-llm-good-views.md
> with its linked spec. Deliver the tested instrument, actual-model smoke artifacts,
> local runtime/storage estimate and proposed frozen research packet. Preserve all
> unrelated work and FROZEN files. Do not launch Task 6 before its conductor and
> runtime gates. Start with native implementation; use a separate raw-data verifier
> for any later scientific result, following loop/ROUTING.md.

## Self-review

The spec maps to Tasks 0–6. All review risks have named tests, all training arms
share a declared CE corpus and budget, and auxiliary compute is measured rather
than called equal by assumption. Prefix-only features prevent answer leakage;
raw-backbone checks distinguish projector success. Revision is explicitly deferred.
Hardware/version/storage choices are resolved at a bounded preflight, not guessed
in this planning session. No training or scientific result is claimed by this plan.
