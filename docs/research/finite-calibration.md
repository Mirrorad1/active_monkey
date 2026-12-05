# Finite calibration command

Run the CPU-only command from the repository root. It accepts an explicit finite family of binary sensor models and a binary decision target.

```sh
uv run --python .venv python -m active_loop.cli.calibrate plan calibration.json
uv run --python .venv python -m active_loop.cli.calibrate plan calibration.json --observations readings.json
uv run --python .venv python -m active_loop.cli.calibrate simulate calibration.json --model 0
```

Use `--strategy information` to query for the most balanced split of the remaining models. The default `targeted` strategy maximizes the number of candidate truths on which it can certify a decision within the budget, then minimizes total reads. Both strategies stop as soon as a common policy is certified or every remaining model is individually incapable of solving the task. The targeted strategy also stops when a splitting query exists but no possible sequence of reads within the remaining budget can certify a decision.

## Configuration

World IDs are zero-based table positions. Within each table, all rows refer to the same ordered worlds. Each model and anchor table is binary and distinct within its collection. The reserve states are excluded from both sets of legal calibration queries.

```json
{
  "models": [[0, 0, 1, 1], [0, 1, 0, 1]],
  "anchors": [[0, 1, 0, 1]],
  "target": [0, 0, 1, 1],
  "initial_queries": [0],
  "adaptive_queries": [1],
  "reserve": [2, 3],
  "max_adaptive_reads": 1
}
```

Supply ordered readings as `[[0, 0], [1, 0]]`. A query response gives `next_query`. A certificate gives a zero-based anchor index and a four-entry `decoder`. At deployment, index the decoder by twice the observed anchor bit plus the sensor bit. A null entry represents a combination outside the surviving models. The certificate evaluates this decoder across every world and consistent model.

Terminal statuses include `certified`, `impossible` for a task that even the individual remaining models cannot solve, `budget_exhausted`, `unresolved` when the legal queries no longer split the model set, `no_gain` when targeted planning finds splitting queries but cannot certify within budget, and `inconsistent` when the model set is empty. In simulation, `reserve_errors` contains the failed held-out states for a certificate. It is null when the planner abstains. Use `simulate calibration.json --sensor external.json` to audit a sensor table supplied outside the model list. A result with `true_model_in_class: false` measures behavior under misspecification.

The tool models deterministic, binary observations, equally weighted sensor hypotheses, and unit read costs. Exact planning enumerates future query outcomes. Use small finite model sets and short budgets.

## Selective operation

Add `--selective` to `plan` or `simulate` to allow a decision on some observation branches.

```sh
uv run --python .venv python -m active_loop.cli.calibrate simulate calibration.json --model 0 --selective
```

The configuration can include fault variants as ordinary model tables. Each listed table carries equal weight and must be distinct. The planner answers a branch only when every compatible world and model in that branch agrees. Its `coverage` reports the current answerable and compatible model/world pair counts, and `remaining_models` names the covered model indices. These are planning counts over the supplied worlds and models. They are separate from the simulation's reserve outcomes.

Selective planning can stop early if the remaining legal reads cannot improve the expected answerable count. By default it maximizes that count and then minimizes reads. With `--strategy information`, the calibrated stopping rule is shared and reads are chosen by most balanced split. Terminal status is `certified` for complete coverage, `partial` for a decoder with some answers, or `abstained` for a decoder with no answers. An empty model set produces `inconsistent`.

Selective simulations list `reserve_answered`, `reserve_abstentions`, and `reserve_errors`. An error is an incorrect emitted answer. A null decoder entry counts as an abstention, including when a sensor outside the configured class produces an unseen observation. Guarantees apply to the supplied model tables that remain compatible with the readings. [Exp 297 fault-envelope example](motor-anchor-selective-guard.md)
