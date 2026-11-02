# A small local language model trained with same-event views

Status: proposed study and implementation specification, 2026-11-02. Planning only;
no model has been downloaded, trained, or evaluated for this study. The user requested
a continuation plan after discussing a four-arm small-LLM comparison. Numerical
settings below are proposed defaults, not empirically selected values.

## Question and claim boundary

Does continued training of SmolLM2-135M with a same-event representation objective
improve observable-outcome prediction and wording robustness beyond ordinary
next-token fine-tuning, without materially degrading held-out language modeling?

This applies the positive-view principle of arXiv:2610.39302 to a pretrained causal
language model. It is NOT a reproduction of its encoder experiments or a consequence
of its theorem. The proposed auxiliary loss uses explicit variance/covariance
regularization, not the paper's exact LeJEPA/SIGReg training recipe. The model's
language, world knowledge, tokenizer, architecture, data grouping and optimization
are supplied. No tabula-rasa, emergent-grammar, active-inference, or evolved-learning
claim follows. Representation alignment alone cannot establish behavioral benefit.

Keep this separate from the October 30 recurrent replay study and the halted sleep
C1 direction. Those plans/results are not amended by this study.

## Staged scope

1. Build a local, offline-capable instrument and validate it with a tiny random model.
2. Benchmark the actual 135M base checkpoint and run bounded development.
3. Freeze the protocol and run a stationary four-arm comparison on fresh seeds.
4. Only after review, propose a separate A→B→A revision study. A 360M replication,
   real creature logs, multimodal alignment, and language-model-from-scratch controls
   are also follow-ups, not automatic extensions.

The first study measures prediction from provided evidence and lexical/combinatorial
generalization. It does not test a new causal law, navigation, autonomous exploration,
or continual learning. Resetting the LLM context between independent examples is
explicit; this is not a continuous-lived-creature experiment.

## Model and local execution

- Base: `HuggingFaceTB/SmolLM2-135M`, not the instruct checkpoint. Resolve and record
  an immutable upstream revision, tokenizer/config/weight hashes and Apache-2.0
  license before any run. Every arm starts from those exact weights.
- Initial choice: full-parameter fine-tuning, float32, PyTorch + Transformers,
  safetensors and existing NumPy/pytest. CPU is the deterministic reference; use
  MPS on Apple Silicon or CUDA only after availability, finite-gradient, and
  checkpoint continuation checks. No automatic CPU fallback during a timed run.
- A named optional `llm-study` dependency group in pyproject.toml/uv.lock is the
  proposed installation boundary. Resolve/pin compatible versions at implementation,
  review the lock diff, and preserve existing dependencies. Run from repo root via
  `uv run --python .venv ...`. No installation during planning.
- Hardware/RAM are unverified: the current sandbox denied the sysctl read. Record
  actual device, available memory, software, peak allocation and throughput during
  preflight. Do not promise runtime or silently switch to LoRA, quantization,
  another model, fewer seeds or a shorter study. Such changes need a dated protocol
  revision before confirmation; LoRA would test a narrower adaptation hypothesis.
- Training uses local numerical compute, with no hosted LLM calls or generated
  teacher explanations. Network is needed only for pinned public artifact downloads.

## Dataset: observable histories, paired independently rendered prompts

Build a small standalone simulator under `experiments/small_llm_views/`; do not
depend on unimplemented October plans or change frozen world code.

Each world has two arbitrary cue names and two door names, a random bijection
between cue names and bits, and a private binary rule. Door success is
`door_bit == cue_bit XOR rule`. The observable task explicitly states that exactly
one of the two doors opens for each cue. Two calibration encounters, one for each
cue, expose a sampled action and its observed opened/closed result. The query
contains a cue, a chosen door, and irrelevant waiting/noise observations; it asks
whether that door will open. Thus the history suffices without the private rule.
Training and test sample both outcomes and whether the queried action repeats or
differs from that cue's calibration action in balanced proportions.

Use 1,000 training worlds × 10 query events = 10,000 unique training events, with
two independent text renderings per event. Each rendering preserves all task facts
but varies sentence structure, ordering of the two calibration records, and
irrelevant notes. One family uses prose and one uses timestamp-free structured
logs. Neither adds privileged facts. Target strings are exactly `opened` and
`closed`; tokenize and score their complete continuations, never assume one token.
Global event/world IDs, rule bits, cue-bit assignments, labels and split IDs are
not input text. Descriptive metadata is stored separately from learner records.

Development and confirmation each have separate seed namespaces. Within a seed:
training 1,000 worlds; validation 100 worlds × 10 events; test 200 worlds × 10 events.
World IDs, name tuples and normalized complete records are disjoint across splits.
Test worlds have two renditions per event: a familiar template family and a
reserved grammar/irrelevant-note family absent from training and validation.
Reserve that renderer in code; do not inspect its model scores during development.
Both views always contain the same sufficient evidence. All views, corruptions,
and queries from a world remain in its split. Reject tokenized examples exceeding
256 tokens; log generation rejections, never silently truncate a cue or answer.

These worlds share the same binary mechanism; held-out worlds are not held-out
causal laws. Pair identity and a sufficient-history task design are provided.
Report unique worlds, unique events, renditions, valid tokens and exposures separately.

## Arms and exact objective

Arms: `original` (untouched checkpoint), `ntp`, `same_event`, `same_observation`.
Original has no training budget and is a reference, not the compute-matched control.
The three trained arms share data/order, initialization, tokenizer, trainable
backbone, projector architecture, optimizer, schedule and evaluation opportunities.

Every update has 8 distinct events and both renderings per event. For all trained
arms, compute ordinary causal next-token cross-entropy on BOTH complete
prompt-plus-answer texts, masking padding only and applying the causal shift once.
This prevents the treatment from receiving extra wording or labels. Evaluate
answers from prompt-only inputs.

For auxiliary loss, perform two additional prompt-only forwards per event, with
independent 10% token-embedding dropout (inverted dropout, no token deletion):
`same_event` uses rendering A and B; `same_observation` uses A and A or B and B,
alternating by event presentation count. NTP executes the same auxiliary inputs
as same_event, but its auxiliary coefficients are zero. Dropout applies only to
auxiliary prompt embeddings, never CE or evaluation. Give each RNG purpose its
own stream so auxiliary draws cannot change data order. Count all forwards,
backwards, tokens, optimizer steps and wall time; report actual compute differences.

Pool the final-layer hidden state at the last real prompt token, under the normal
causal mask. Project through `Linear(hidden,128) → GELU → Linear(128,32)` with no
batch normalization. The backbone receives auxiliary gradients; no detachment or
teacher target. The projector is discarded for answer generation. NTP contains
the same head, unused for optimization, with this difference disclosed.

For paired batches Z1,Z2 of shape [8,32], define:

- I = mean squared elementwise difference between Z1 and Z2.
- V = sum over the two views of mean `relu(1 - sqrt(var(Z, unbiased=True)+1e-4))`.
- C = sum over views of squared off-diagonal entries of sample covariance, divided
  by 32; center each batch and divide the covariance product by batch_size−1.
- A = I + V + 0.04 C; total loss = token CE + λ A.
- λ = 0 for NTP and 0.1 for both hybrids. Record every component separately.

This is a VICReg-style hybrid with a small-batch covariance estimate, not a claim
of exact whitening or theorem conditions. No embedding normalization before V.
Use actual batch size 8 for these statistics; gradient accumulation cannot be
reported as a larger covariance batch. Collapse/poor performance are outcomes,
not reasons to exclude seeds. Nonfinite numerical errors are instrument failures.

Initial training: 2 epochs, 2,500 optimizer steps per arm, AdamW lr=2e-5,
betas=(0.9,0.999), eps=1e-8, weight decay=0.01 excluding biases/norm parameters,
100-step linear warmup then linear decay to zero, global gradient clip=1.0.
Use gradient checkpointing and `use_cache=False` for training. Keep batch size,
dtype and dropout fixed across arms. Final-step checkpoint is the scored checkpoint;
no selection by test or best-looking epoch. No automatic hyperparameter sweep.

## Evaluation and proposed confirmation rule

Primary endpoint: accuracy on the reserved-renderer test set at the final step.
Select the answer with higher full-continuation log probability; ties count as
wrong. Also report binary normalized probabilities and Brier score, noting that
these probabilities condition on the two candidate answers. Report unconstrained
greedy generated answers separately (fixed 8-new-token cap, normalized first word;
anything other than opened/closed is wrong). Do not conflate scoring with generation.

Diagnostics: familiar-renderer accuracy, same-event answer consistency across
renderings, backbone and projector retrieval Recall@1 on held-out event pairs,
per-dimension standard deviations, covariance effective rank, all losses and costs.
No fitted nonlinear probe may substitute for the behavioral endpoint. Retrieval
ties are handled explicitly; a constant embedding must not pass by sort order.

Language retention: mean token NLL on 256 nonoverlapping 128-token windows from
the WikiText-2 raw test split, in deterministic file order, never used for training.
Pin dataset revision/content hashes, tokenizer and window definition. Record its
license. This is a narrow language-retention check, not a broad chat benchmark.
If unavailable, stop rather than inventing a replacement after results are visible.

Proposed fresh confirmation: 8 seed blocks, each pairing all trained arms and the
original reference on identical worlds and probes. Joint success requires, in
at least 6/8 of the SAME seed blocks:

1. Same-event reserved-renderer accuracy exceeds EACH of NTP and same-observation
   by at least 0.03 absolute, and is at least 0.75.
2. Its familiar-renderer accuracy is no more than 0.02 below NTP.
3. Its greedy-answer accuracy on the reserved renderer is no more than 0.02 below NTP.
4. Its general-text token NLL is no more than 0.10 nats/token above EACH of original
   and NTP. These practical thresholds are proposals, not paper-derived constants.

All 8 blocks must have complete records, declared data and training budgets, and
finite numerical results. Valid performance failure is NEGATIVE, including collapse;
incomplete runs or leakage are instrument failures. Report every conjunct and seed,
paired effects and descriptive uncertainty; 6/8 is not a p-value. If the task proves
too easy/hard in development, disclose it and redesign before freezing confirmation;
never turn a poor-performing confirmation seed into an invalid one. No general
claim about LLM reasoning, chat quality or the paper's sample-efficiency factor.

## Runtime, storage and research gates

- Smoke: tiny random architecture offline, then actual checkpoint for 20 steps;
  15-minute actual-model cap. Time startup separately from steady-state updates.
- Development: 2 seed blocks × 3 trained arms at the full stated horizon, 2-hour
  total cap. Estimate the full confirmation cost, evaluation and I/O included.
- Confirmation: 24 trained runs, one accelerator job at a time, proposed 8-hour
  total cap. Shared accelerator/memory, not GIL-bound ecology, limits parallelism.
  Do not launch if the projection exceeds the cap. Save partial state at limits;
  reducing work requires a dated redesign and new freeze.
- Keep model/optimizer/RNG/loader progress in complete resumable checkpoints,
  plus portable model/tokenizer exports. CPU continuation must match uninterrupted
  execution; MPS/CUDA tolerance and nondeterminism are measured/disclosed separately.
- Float32 weights plus two Adam moment arrays alone are approximately 1.62 GB/run
  at 135M parameters, before other files. Measure actual peak disk and retain all
  final checkpoints plus one rolling recovery checkpoint for the active run.
  Confirm storage feasibility before long runs; no surprise multi-GB git additions.
- Commit scripts, config, raw per-example scores, source/data manifests and log
  atomically under PROTOCOL. Version large trained artifacts with Git LFS if available
  and verified; otherwise resolve storage before long runs. Do not silently omit
  required checkpoints, modify global git config, or upload/publish model artifacts.

Implementation/smoke is engineering delivery. Freeze the executable predeclaration
with the designated Loop B conductor before confirmatory research; independent raw
verification and conductor adjudication follow ROUTING/VALIDATION. Reserve the next
experiment number at execution, not here. No persistent creature changes or old-log
rewrites. The proposed budgets are planning ceilings, not an unattended-run request.

## Sources

- [Positive-view paper](https://arxiv.org/html/2610.39302v1), especially §§2,3,5.
- [Author code](https://github.com/galilai-group/prh-proof), MIT; metrics are useful
  references, but importing the full CUDA training stack is unnecessary.
- [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M), base model card.
- [VICReg](https://arxiv.org/abs/2105.04906), established variance/covariance approach.
- [Transformers Llama API](https://huggingface.co/docs/transformers/model_doc/llama)
  and [PyTorch MPS](https://docs.pytorch.org/docs/stable/notes/mps.html).
- Project: `loop/VALIDATION.md`, `loop/PROTOCOL.md`, `loop/ROUTING.md`, and the
  October 28 predictive-development and October 30 local-replay specifications.
