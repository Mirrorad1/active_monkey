"""Exp 301 predeclaration. Select a diagnostic policy with an explicit error bound.

Keep the prior 16 worlds, tasks, guard, basis and deployment reserve.
Freeze candidate query policies from Exp 300's raw frontier (all menus
and penalties) plus its generic veto reference. Order by ascending
site and penalty, generic last, and retain the first occurrence of
each identical query map. All candidate policies take one extra
diagnostic read and use the public selective decoder.

Construct a fresh finite population by forcing either label on each
contiguous length-four window of every guarded sensor. Remove tables
in the guard and any Exp 299 or Exp 300 design, tuning or test bank.
Keep tables compatible with the guarded basis readings, deduplicated.
Separately stress flips of any pair of reserve positions of each
guarded sensor with the same exclusions and remove the entire fresh
population. Score this outside family descriptively.

One sensor table is one risk unit: a failure is any wrong answer
over the fixed 12 tasks and four reserve worlds. Coverage is total
correct answers over those task/world opportunities. For each of
16 splits (random.Random seeds 30100..30115), use a uniform random
sample of floor(3*N/4) distinct tables to tune and the disjoint
complement to audit. Select maximum tuning correct answers under
an upper confidence bound of 1/5 on the remaining failure rate.
Invert the lower hypergeometric tail at alpha=1/(20*M) for M distinct
policies, retaining possible totals K with P_K(X<=x)>alpha; subtract
the observed x errors and divide by remaining population size.
Ties use fewer tuning failures then first policy index. Include the
generic policy in candidates; if no candidate qualifies, abstain
without a diagnostic. Compare naive selection using tuning rate <=1/5
and the same tie rules, plus the frozen generic reference.

Hypothesis: no bounded split breaches the finite-population cap,
at least 12 of 16 choose a nonfallback policy, and bounded pooled
correct answers are at least half of generic across the holdouts.
Falsifier: any conjunct fails. INVALID if pools overlap previous
tables or each other, either outside pool is empty, split trace
fails its randomization check, or coverage masks/read budgets fail.
Bound is simultaneous over policies for one randomized split only;
these overlapping splits are descriptive repetitions, not independent.
The out-of-family pressure cannot inherit the tuning bound.
"""


import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import perf_counter, process_time

from active_loop import calibration_risk
from active_loop.calibration_risk import remaining_error_upper, select_policy
from experiments import exp299_calibration_diagnostic_access as access
from experiments import exp300_calibration_layout_frontier as frontier
from experiments.exp298_calibration_fault_diagnostics import signature


ROOT = Path(__file__).resolve().parent
FROZEN = ROOT / "outputs" / "exp300.txt"
CAP = Fraction(1, 5)
SEEDS = range(30100, 30116)


def banks():
    earlier = set(access.GUARDED)
    for bank in (*access.banks(), *frontier.banks()):
        earlier.update(bank)
    window = {
        changed
        for model in access.GUARDED for i in range(len(access.WORLDS) - 3)
        for changed in (model | (15 << i), model & ~(15 << i))
    }
    double_spike = {
        model ^ (1 << a) ^ (1 << b)
        for model in access.GUARDED for a in access.RESERVE for b in access.RESERVE if a < b
    }
    histories = set(access.groups(access.GUARDED))
    eligible = lambda bank: tuple(t for t in sorted(bank - earlier) if signature(t, access.BASIS) in histories)
    population = eligible(window)
    outside = eligible(double_spike - set(population))
    if not population or not outside:
        raise ValueError("empty fresh bank")
    return population, outside


def query_maps(archived):
    choices = {}
    seen = set()
    for layout, rows in sorted(archived["frontier"].items(), key=lambda row: int(row[0])):
        for penalty, row in sorted(rows.items(), key=lambda row: int(row[0])):
            mapping = {(task, tuple(history)): query for task, history, query in row["queries"]}
            fingerprint = tuple(sorted(mapping.items()))
            if fingerprint not in seen:
                choices[f"site_{layout}_penalty_{penalty}"] = mapping
                seen.add(fingerprint)
    design = access.groups(archived["design_bank"])
    menu = tuple(archived["layouts"][str(archived["generic_site"])])
    generic = {
        (task, history): access.select_query(version, design[history], menu)
        for task in access.TASKS for history, version in access.groups(access.GUARDED).items()
    }
    fingerprint = tuple(sorted(generic.items()))
    if fingerprint not in seen:
        choices["generic"] = generic
    generic_name = next(name for name, mapping in choices.items() if mapping == generic)
    return choices, generic_name


def evaluate_bank(bank, policies, evaluators):
    rows = []
    for truth in bank:
        reading = signature(truth, access.BASIS)
        lookup = {}
        for task, evaluator in evaluators.items():
            for query in {mapping[task, reading] for mapping in policies.values()}:
                record = evaluator(truth, query, access.RESERVE)
                if record[1] != 5 or record[-1] & ~record[-2]:
                    raise ValueError("invalid diagnostic record")
                lookup[task, query] = frontier.outcome_counts(record, len(access.RESERVE))
        scores = [
            tuple(sum(lookup[task, mapping[task, reading]][i] for task in evaluators) for i in range(3))
            for mapping in policies.values()
        ]
        rows.append({"truth": truth, "scores": scores})
    return rows


def score_selection(rows, ids, policy):
    if policy is None:
        return 0, 0, 0
    values = [rows[i]["scores"][policy] for i in ids]
    return sum(c for c, _, _ in values), sum(w for _, w, _ in values), sum(w > 0 for _, w, _ in values)


def split_result(seed, population, outside, candidates, generic):
    n = len(population) * 3 // 4
    tuning = sorted(Random(seed).sample(range(len(population)), n))
    heldout = sorted(set(range(len(population))) - set(tuning))
    tuning_scores = [score_selection(population, tuning, i) for i in range(candidates)]
    eligible = [(correct, errors) for correct, _, errors in tuning_scores]
    bounded = select_policy(eligible, len(population), n, CAP, bounded=True)
    naive = select_policy(eligible, len(population), n, CAP, bounded=False)
    upper = [
        remaining_error_upper(len(population), n, errors, Fraction(1, 20 * candidates))
        for _, errors in eligible
    ]
    selections = {"bounded": bounded, "naive": naive, "generic": generic}
    return {
        "seed": seed, "tuning_ids": tuning, "heldout_ids": heldout,
        "tuning_scores": tuning_scores, "upper_remaining_failure_tables": upper,
        "selections": selections,
        "heldout_scores": {arm: score_selection(population, heldout, policy) for arm, policy in selections.items()},
        "outside_scores": {
            arm: score_selection(outside, range(len(outside)), policy) for arm, policy in selections.items()
        },
    }


def run(smoke):
    wall, cpu = perf_counter(), process_time()
    archived = json.loads(FROZEN.read_text())
    policies, generic_name = query_maps(archived)
    population, outside = banks()
    evaluators = {task: frontier.task_evaluator(task) for task in access.TASKS}
    rows = evaluate_bank(population, policies, evaluators)
    stress = evaluate_bank(outside, policies, evaluators)
    seeds = tuple(SEEDS)[:1] if smoke else SEEDS
    names = list(policies)
    splits = [split_result(seed, rows, stress, len(names), names.index(generic_name)) for seed in seeds]
    return {
        "scope": "timing sample of frozen splits" if smoke else "Exp 301 complete finite-population risk suite",
        "policy_archive_sha256": sha256(FROZEN.read_bytes()).hexdigest(),
        "policy_names": names, "generic": generic_name, "cap": str(CAP),
        "policy_maps": {key: [[task, reading, q] for (task, reading), q in value.items()]
                        for key, value in policies.items()},
        "sensor_score_columns": ("correct", "wrong", "abstained"),
        "aggregate_columns": ("correct", "wrong", "sensor_failures"),
        "population": rows, "outside": stress, "splits": splits,
        "source_sha256": {
            Path(path).name: sha256(Path(path).read_bytes()).hexdigest()
            for path in (__file__, calibration_risk.__file__, access.__file__, frontier.__file__)
        },
        "wall_seconds": perf_counter() - wall, "cpu_seconds": process_time() - cpu,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    print(json.dumps(run(parser.parse_args().smoke), sort_keys=True))
