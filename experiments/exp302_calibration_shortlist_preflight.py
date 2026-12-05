"""Exp 302 predeclaration. Size a small policy library before risk selection.

Keep the Exp 301 sensor-level error unit, 20% cap, simultaneous 95%
finite-population bound, tasks, reserve and frozen library. Use the
entire Exp 301 population only as development. Always keep generic
in the shortlist, and add the non-generic policy with fewest
development sensor failures, then most correct answers, then earliest
archive index. The full reference retains all archive policies.
Design error rate is max(1/8, larger development failure fraction
of the two shortlisted policies).

Fresh population: from each guarded table force either label on
each contiguous window of length 5, 6 or 7, then flip one position
outside that window. Outside stress: flip one prospective diagnostic
site and two distinct reserve positions on a guarded table. Dedup,
exclude all guarded and earlier Exp 299/300/301 bank tables, require
guarded-compatible basis readings, and remove fresh population
members from stress. No fresh outcome enters the shortlist, rate,
or sample sizing.

Choose the smallest n from ceil(N/2) through floor(4N/5) for which
the two-policy upper bound passes the cap at ceil(n * design rate).
Report the full-library bound at the same n and count. If no n exists,
abort before scoring. For 16 paired splits use Random seeds 30200
through 30215 to sample n tuning tables without replacement. Choose
maximum tuning correct subject to the exact remaining-population
bound within each library, with Exp 301 tie and abstention rules.
Generic is a descriptive reference. Outside results inherit no bound.

Hypothesis: the sized shortlist deploys in at least 12 splits, in at
least four more splits than full, with no observed remaining-cap
breach, and strictly more pooled correct answers than full.
Falsifier: any failed conjunct. INVALID for bad bank separation,
missing or duplicate tables, missing choices or incorrect random
partitions, invalid masks or unequal diagnostic cost among deployed
policies. Repeated splits overlap and are descriptive repetitions.
"""


import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from random import Random
from time import perf_counter, process_time

from active_loop import calibration_risk as risk
from active_loop.calibration_risk import first_feasible_sample, remaining_error_upper, select_policy
from experiments import exp299_calibration_diagnostic_access as access
from experiments import exp300_calibration_layout_frontier as frontier
from experiments import exp301_calibration_error_budget as predecessor
from experiments.exp298_calibration_fault_diagnostics import signature


DEVELOPMENT = Path(__file__).resolve().parent / "outputs" / "exp301.txt"
CAP = Fraction(1, 5)
SEEDS = range(30200, 30216)


def banks():
    used = set(access.GUARDED)
    for bank in (*access.banks(), *frontier.banks(), *predecessor.banks()):
        used.update(bank)
    histories = set(access.groups(access.GUARDED))
    population, outside = set(), set()
    for sensor in access.GUARDED:
        for width in (5, 6, 7):
            for start in range(len(access.WORLDS) + 1 - width):
                window = ((1 << width) - 1) << start
                for forced in (sensor | window, sensor & ~window):
                    population.update(forced ^ (1 << world) for world in access.WORLDS if not window & (1 << world))
        outside.update(
            sensor ^ (1 << query) ^ (1 << first) ^ (1 << second)
            for query in access.PROSPECTIVE for first, second in combinations(access.RESERVE, 2)
        )

    def eligible(values):
        return tuple(sensor for sensor in sorted(values - used) if signature(sensor, access.BASIS) in histories)

    population = eligible(population)
    stress = eligible(outside - set(population))
    if not population or not stress:
        raise ValueError("empty new population or stress bank")
    return population, stress


def shortlist(development):
    names = development["policy_names"]
    generic = names.index(development["generic"])
    scores = [
        predecessor.score_selection(development["population"], range(len(development["population"])), index)
        for index in range(len(names))
    ]
    best = min((i for i in range(len(names)) if i != generic), key=lambda i: (scores[i][2], -scores[i][0], i))
    retained = tuple(sorted((best, generic)))
    rate = max(Fraction(1, 8), *(Fraction(scores[i][2], len(development["population"])) for i in retained))
    return retained, generic, rate, scores


def split_result(seed, n, rows, outside, libraries, generic, count):
    tuning = sorted(Random(seed).sample(range(len(rows)), n))
    heldout = sorted(set(range(len(rows))) - set(tuning))
    scores = [predecessor.score_selection(rows, tuning, i) for i in range(count)]
    selections = {"generic": generic}
    bounds = {}
    for label, indices in libraries.items():
        tuning_scores = [(scores[i][0], scores[i][2]) for i in indices]
        choice = select_policy(tuning_scores, len(rows), n, CAP, bounded=True)
        selections[label] = indices[choice] if choice is not None else None
        bounds[label] = [
            remaining_error_upper(len(rows), n, errors, Fraction(1, 20 * len(indices)))
            for _, errors in tuning_scores
        ]
    return {
        "seed": seed, "tuning_ids": tuning, "heldout_ids": heldout,
        "tuning_scores": scores, "bounds": bounds, "selections": selections,
        "heldout_scores": {arm: predecessor.score_selection(rows, heldout, index)
                           for arm, index in selections.items()},
        "outside_scores": {arm: predecessor.score_selection(outside, range(len(outside)), index)
                           for arm, index in selections.items()},
    }


def run(smoke):
    wall, cpu = perf_counter(), process_time()
    development = json.loads(DEVELOPMENT.read_text())
    archived = json.loads(predecessor.FROZEN.read_text())
    policies, _ = predecessor.query_maps(archived)
    if list(policies) != development["policy_names"]:
        raise ValueError("development candidates changed")
    retained, generic, rate, development_scores = shortlist(development)
    population, outside = banks()
    total = len(population)
    sizing = first_feasible_sample(total, (total + 1) // 2, 4 * total // 5, rate, CAP, len(retained))
    if sizing is None:
        raise ValueError("risk preflight failed before scoring fresh outcomes")
    n, projected, upper = sizing
    full_upper = remaining_error_upper(total, n, projected, Fraction(1, 20 * len(policies)))
    evaluators = {task: frontier.task_evaluator(task) for task in access.TASKS}
    rows = predecessor.evaluate_bank(population, policies, evaluators)
    stress = predecessor.evaluate_bank(outside, policies, evaluators)
    libraries = {"short": retained, "full": tuple(range(len(policies)))}
    seeds = tuple(SEEDS)[:1] if smoke else SEEDS
    splits = [split_result(seed, n, rows, stress, libraries, generic, len(policies)) for seed in seeds]
    return {
        "scope": "timing sample of frozen splits" if smoke else "Exp 302 complete sized shortlist suite",
        "development_sha256": sha256(DEVELOPMENT.read_bytes()).hexdigest(),
        "policy_archive_sha256": sha256(predecessor.FROZEN.read_bytes()).hexdigest(),
        "policy_names": list(policies), "libraries": libraries, "generic": generic, "cap": str(CAP),
        "development_count": len(development["population"]), "development_scores": development_scores,
        "preflight": {
            "projected_rate": str(rate), "tuning_count": n, "projected_failures": projected,
            "short_upper": upper, "full_upper": full_upper,
        },
        "sensor_score_columns": ("correct", "wrong", "abstained"),
        "aggregate_columns": ("correct", "wrong", "sensor_failures"),
        "population": rows, "outside": stress, "splits": splits,
        "source_sha256": {
            Path(path).name: sha256(Path(path).read_bytes()).hexdigest()
            for path in (__file__, risk.__file__, predecessor.__file__, access.__file__, frontier.__file__)
        },
        "wall_seconds": perf_counter() - wall, "cpu_seconds": process_time() - cpu,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    print(json.dumps(run(parser.parse_args().smoke), sort_keys=True))
