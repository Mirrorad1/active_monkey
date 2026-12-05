"""Exp 303 predeclaration. Test explicit error caps for two fault families.

Freeze the Exp 302 two-policy shortlist and retain both original query
maps and a suppressed-answer version of each, in that order. Learn each
suppression mask solely from Exp 301 population and Exp 302 population
and outside tables. If a task gives a wrong answer at a reserve world
for a (basis readings, diagnostic signal) transcript on any development
table, withhold that task/world answer on that same transcript. Keep the
same one-extra-read budget and the same 48 opportunities per sensor.

Fresh window family: force either label on a contiguous width 5, 6 or 7
window of a guarded table and XOR two distinct positions outside it.
Fresh spike family: XOR two or three distinct prospective sites and
one or two distinct reserve sites. Outside stress: XOR two distinct
existing diagnostic sites and three distinct reserve sites. Deduplicate,
require a guarded-compatible basis, exclude the guard and all Exp 299
through 302 banks, and assign any overlaps to window first, spike
second, stress last.

Preflight each family using the larger of 1/8 and the two masked
policies' observed development failure fractions (Exp 301/302
populations combined for window and Exp 302 outside for spike).
Take the first n from ceil(N/2) to floor(4N/5) with an upper bound
at projected ceil(n * rate) at most 1/5, using alpha=1/160 for four
candidates and two families. Abort before fresh scoring if infeasible.

For 16 paired splits indexed 0..15 use independent Random seeds
30300+2*i for window and 30301+2*i for spike. Sample uniformly
without replacement. All arms share both tuning samples and holdouts.
A sensor fails if any of its 48 reserve answers is wrong. Choose most
correct on the two tuning sets combined, ties by fewer tuning sensor
failures then frozen candidate index. Joint eligibility requires exact
remaining-failure bounds <=1/5 separately on both declared families.
The window-only ablation drops the spike bound and shares the scores,
alpha and budget. The generic reference is the original unmasked
generic policy. None is a no-read, all-abstain fallback. Bounds apply
to one randomized split. Stress and overlapping repetitions are
descriptive.

Hypothesis: joint deploys in at least 12 of 16 splits with no
held-out cap breach on either declared family, at least as many pooled
correct answers as generic on each family, and at least 10 percent more
pooled correct answers over the two families combined.
Falsifier: any failed conjunct. INVALID for bad isolation, empty or
duplicate banks, incorrect partitions, wrong mask construction,
invalid decoder masks or mismatched diagnostic costs. The stress family
and window-only ablation do not enter the primary gate.
"""


import argparse
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from random import Random
from time import perf_counter, process_time

from active_loop.calibration import bit
from active_loop.calibration_risk import first_feasible_sample, remaining_error_upper
from experiments import exp301_calibration_error_budget as budget
from experiments import exp302_calibration_shortlist_preflight as shortlist
from experiments.exp298_calibration_fault_diagnostics import signature

access, frontier = budget.access, budget.frontier
CAP = Fraction(1, 5)
ALPHA = Fraction(1, 160)
FAMILIES = ("window", "spike")
RESERVE_MASK = sum(1 << w for w in access.RESERVE)
LATEST = budget.ROOT / "outputs" / "exp302.txt"


def banks():
    used = set(access.GUARDED).union(*access.banks(), *frontier.banks(), *budget.banks(), *shortlist.banks())
    histories = set(access.groups(access.GUARDED))

    def eligible(values):
        return {truth for truth in values if truth not in used and signature(truth, access.BASIS) in histories}

    window = eligible(
        forced ^ (1 << a) ^ (1 << b)
        for width in (5, 6, 7)
        for start in range(len(access.WORLDS) + 1 - width)
        for mask in [((1 << width) - 1) << start]
        for a, b in combinations((w for w in access.WORLDS if not (1 << w) & mask), 2)
        for sensor in access.GUARDED
        for forced in (sensor | mask, sensor & ~mask)
    )

    def spikes(sites, site_counts, reserve_counts):
        flips = {
            sum(1 << w for w in observed + reserved)
            for n in site_counts for observed in combinations(sites, n)
            for r in reserve_counts for reserved in combinations(access.RESERVE, r)
        }
        return eligible(sensor ^ flip for sensor in access.GUARDED for flip in flips)

    spike = spikes(access.PROSPECTIVE, (2, 3), (1, 2)) - window
    outside = spikes(access.EXISTING, (2,), (3,)) - window - spike
    if not all((window, spike, outside)):
        raise ValueError("empty confirmation or stress bank")
    return {name: sorted(truths) for name, truths in (("window", window), ("spike", spike), ("stress", outside))}


def decode_bank(bank, maps, tasks):
    rows = []
    for truth in bank:
        readings = signature(truth, access.BASIS)
        decoded = []
        for mapping in maps:
            records = []
            for task, evaluate in tasks.items():
                query = mapping[task, readings]
                if query not in access.EXISTING + access.PROSPECTIVE or query in access.RESERVE:
                    raise ValueError("invalid diagnostic location")
                _, reads, _, answered, wrong = evaluate(truth, query, access.RESERVE)
                if reads != 5 or answered & ~RESERVE_MASK or wrong & ~answered:
                    raise ValueError("invalid diagnostic count or decoder mask")
                records.append((answered, wrong))
            decoded.append(records)
        rows.append((truth, decoded))
    return rows


def transcript(task, truth, mapping):
    readings = signature(truth, access.BASIS)
    return task, readings, bit(truth, mapping[task, readings])


def learn_suppression(rows, maps, tasks):
    blocked = [defaultdict(int) for _ in maps]
    for truth, decoded in rows:
        for record, mapping, mask in zip(decoded, maps, blocked, strict=True):
            for task, (_, wrong) in zip(tasks, record, strict=True):
                if wrong:
                    mask[transcript(task, truth, mapping)] |= wrong
    return blocked


def score_rows(decoded, maps, blocked, tasks):
    opportunities = len(access.RESERVE) * len(tasks)
    rows = []
    for truth, records in decoded:
        originals, suppressed = [], []
        for record, mapping, mask in zip(records, maps, blocked, strict=True):
            answers = errors = safe_answers = safe_errors = 0
            for task, (answered, wrong) in zip(tasks, record, strict=True):
                keep = ~mask.get(transcript(task, truth, mapping), 0)
                answers += answered.bit_count()
                errors += wrong.bit_count()
                safe_answers += (answered & keep).bit_count()
                safe_errors += (wrong & keep).bit_count()
            originals.append((answers - errors, errors, opportunities - answers))
            suppressed.append((safe_answers - safe_errors, safe_errors, opportunities - safe_answers))
        rows.append({"truth": truth, "scores": originals + suppressed})
    return rows


def choose(scores, upper, heldout, required):
    count = len(scores[required[0]])
    eligible = (
        i for i in range(count)
        if all(upper[name][i] <= CAP * heldout[name] for name in required)
    )
    return max(
        eligible,
        key=lambda i: (
            sum(family[i][0] for family in scores.values()),
            -sum(family[i][2] for family in scores.values()),
            -i,
        ),
        default=None,
    )


def split_result(index, sizing, rows, count, generic):
    tuning_ids, heldout_ids, scores, upper, heldout = {}, {}, {}, {}, {}
    for offset, name in enumerate(FAMILIES):
        total, (sampled, _, _) = len(rows[name]), sizing[name]
        tuning_ids[name] = sorted(Random(30300 + 2 * index + offset).sample(range(total), sampled))
        heldout_ids[name] = sorted(set(range(total)) - set(tuning_ids[name]))
        heldout[name] = len(heldout_ids[name])
        scores[name] = [budget.score_selection(rows[name], tuning_ids[name], i) for i in range(count)]
        upper[name] = [remaining_error_upper(total, sampled, errors, ALPHA) for _, _, errors in scores[name]]
    choices = {
        "joint": choose(scores, upper, heldout, FAMILIES),
        "window_only": choose(scores, upper, heldout, ("window",)),
        "generic": generic,
    }
    heldout_ids["stress"] = range(len(rows["stress"]))
    return {
        "index": index, "tuning_ids": tuning_ids, "scores": scores, "upper": upper, "choices": choices,
        "audit": {
            arm: {name: budget.score_selection(bank, heldout_ids[name], selected) for name, bank in rows.items()}
            for arm, selected in choices.items()
        },
    }


def run(smoke):
    wall, cpu = perf_counter(), process_time()
    archive = json.loads(budget.FROZEN.read_text())
    previous = json.loads(shortlist.DEVELOPMENT.read_text())
    latest = json.loads(LATEST.read_text())
    catalog, _ = budget.query_maps(archive)
    retained, generic, _, _ = shortlist.shortlist(previous)
    names = [list(catalog)[i] for i in retained]
    maps = [catalog[name] for name in names]
    candidates = names + [name + "_masked" for name in names]
    tasks = {task: frontier.task_evaluator(task) for task in access.TASKS}
    development = {
        "window": [row["truth"] for src in (previous, latest) for row in src["population"]],
        "spike": [row["truth"] for row in latest["outside"]],
    }
    dev_decoded = {name: decode_bank(bank, maps, tasks) for name, bank in development.items()}
    blocked = learn_suppression((row for bank in dev_decoded.values() for row in bank), maps, tasks)
    banks_by_family = banks()
    past = set().union(*map(set, development.values()))
    seen = set(past)
    for bank in banks_by_family.values():
        if len(set(bank)) != len(bank) or seen.intersection(bank):
            raise ValueError("non-disjoint confirmation bank")
        seen.update(bank)
    preflight, sizing = {}, {}
    for name, decoded in dev_decoded.items():
        scores = score_rows(decoded, maps, blocked, tasks)
        failures = [budget.score_selection(scores, range(len(scores)), i)[2] for i in range(len(candidates))]
        rate = max(Fraction(1, 8), *(Fraction(n, len(scores)) for n in failures[len(names):]))
        size = len(banks_by_family[name])
        design = first_feasible_sample(size, (size + 1) // 2, 4 * size // 5, rate, CAP, 2 * len(candidates))
        if design is None:
            raise ValueError(f"no feasible preflight for {name} before fresh scoring")
        sizing[name] = design
        preflight[name] = {"projected_rate": str(rate), "development_failures": failures, "sizing": design}

    fresh_decoded = {name: decode_bank(bank, maps, tasks) for name, bank in banks_by_family.items()}
    rows = {name: score_rows(decoded, maps, blocked, tasks) for name, decoded in fresh_decoded.items()}
    return {
        "scope": "one frozen split for timing" if smoke else "Exp 303 complete two-family cap suite",
        "cap": str(CAP), "alpha": str(ALPHA), "candidates": candidates, "tasks": list(tasks),
        "basis": access.BASIS, "reserve": access.RESERVE,
        "query_maps": [[(*key, query) for key, query in sorted(mapping.items())] for mapping in maps],
        "suppression": [[(*key, mask) for key, mask in sorted(policy.items())] for policy in blocked],
        "excluded_truths": sorted(set(access.GUARDED).union(
            *access.banks(), *frontier.banks(), *budget.banks(), *shortlist.banks()
        )),
        "guarded": access.GUARDED, "existing": access.EXISTING, "prospective": access.PROSPECTIVE,
        "decoded_columns": ("answered_mask", "wrong_mask"),
        "aggregate_columns": ("correct", "wrong", "sensor_failures"),
        "development": dev_decoded, "fresh": fresh_decoded, "preflight": preflight,
        "splits": [
            split_result(index, sizing, rows, len(candidates), retained.index(generic))
            for index in range(1 if smoke else 16)
        ],
        "source_sha256": {
            Path(path).name: sha256(Path(path).read_bytes()).hexdigest()
            for path in (__file__, budget.__file__, shortlist.__file__, access.__file__, frontier.__file__,
                         budget.FROZEN, shortlist.DEVELOPMENT, LATEST)
        },
        "wall_seconds": perf_counter() - wall, "cpu_seconds": process_time() - cpu,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    print(json.dumps(run(parser.parse_args().smoke), sort_keys=True))
