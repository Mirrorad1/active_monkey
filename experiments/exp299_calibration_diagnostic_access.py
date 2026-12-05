"""Exp 299 predeclaration. Does one new diagnostic location improve decisions?

Sixteen positions. Nominal sensors have threshold 2..9 and optional
dropout at threshold+1 or +2. Guarded union adds force 1 high, force
13 low, and both. Tasks: thresholds 2..10, intervals [3,8] and [5,10],
and odd position. Balanced one-bit anchors are odd, >=8, and [4,11].
Decide using one anchor and one sensor read. Planning uses all worlds.
Basis 0,4,8,12. Existing diagnostics 2,6,10,14. Candidate new diagnostic
sites 3,7,11,15. Common deployment reserve 1,5,9,13.

Design bank flips two adjacent bits of guarded tables then excludes
guarded tables. Held-out windows force either bit on any contiguous
three-position window. Held-out spikes flip one reserve position.
Deduplicate each pool, exclude all guarded and design tables, and
retain only tables consistent with some guard on the basis. Use the
guarded tables as in-class controls. Score each outside pool separately.

Choose one added site on the design bank only. For each initial history,
count consistent design faults that each query vetoes against the
compatible guarded models. For a candidate site, sum over histories
the maximum count using existing sites plus the candidate. Maximize
that sum and tie by lowest site. Compare existing-only and expanded
query menus; each selects the maximum veto count for its history, ties
by balanced split then smallest site, and takes exactly one extra read.
Also report forced use of the added site and guarded with no extra read.
Use the public selective decoder after the query or abstain on a veto.

Hypothesis: on hidden window faults, access cuts wrong reserve
answers at least 1/10 relative to existing-only (existing errors
positive), with correct-answer loss no more than 1/100 of all window
reserve opportunities. Require zero control errors/vetoes in all arms,
and at least one window table indistinguishable on the full existing
menu but vetoed by the expanded policy. Falsifier: any failed gate.
INVALID for missing/duplicate cells, empty or contaminated pools,
reserve overlap, mismatched read budgets, or output masks outside
the reserve. Reserve-only spike vetoes are a descriptive check.
"""


import argparse
from collections import defaultdict
from functools import cache
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from time import perf_counter, process_time

from active_loop import calibration
from active_loop.calibration import Calibration, bit, checked_bits
from experiments import exp297_calibration_selective_guard as selective
from experiments import exp298_calibration_fault_diagnostics as diagnostics
from experiments.exp297_calibration_selective_guard import evaluate
from experiments.exp298_calibration_fault_diagnostics import policy, signature


WORLDS = tuple(range(16))
BASIS = (0, 4, 8, 12)
EXISTING = (2, 6, 10, 14)
PROSPECTIVE = (3, 7, 11, 15)
RESERVE = (1, 5, 9, 13)
ANCHORS = ([w % 2 for w in WORLDS], [int(w >= 8) for w in WORLDS], [int(4 <= w <= 11) for w in WORLDS])
ANCHOR_BITS = tuple(checked_bits(row, "anchor") for row in ANCHORS)
TASKS = {f"threshold_{t}": [int(w >= t) for w in WORLDS] for t in range(2, 11)}
TASKS.update({f"interval_{l}_{r}": [int(l <= w <= r) for w in WORLDS] for l, r in ((3, 8), (5, 10))})
TASKS["odd_position"] = ANCHORS[0]
NOMINAL = tuple(sorted({
    sum(1 << w for w in WORLDS if w >= t and (n == 0 or w != t + n))
    for t, n in product(range(2, 10), (0, 1, 2))
}))
EARLY, LATE = 1 << 1, ~(1 << 13)
GUARDED = tuple(sorted({v for t in NOMINAL for v in (t, t | EARLY, t & LATE, (t | EARLY) & LATE)}))
ARMS = ("guard", "existing", "expanded", "forced")


def groups(tables):
    result = defaultdict(list)
    for table in tables:
        result[signature(table, BASIS)].append(table)
    return result


@cache
def banks():
    guarded = set(GUARDED)
    design = {
        truth ^ (3 << start) for truth in GUARDED for start in range(len(WORLDS) - 1)
    } - guarded
    windows = {
        shifted for truth in GUARDED for start in range(len(WORLDS) - 2)
        for shifted in (truth | (7 << start), truth & ~(7 << start))
    }
    spikes = {truth ^ (1 << world) for truth in GUARDED for world in RESERVE}
    histories = set(groups(GUARDED))

    def outside(pool):
        return tuple(truth for truth in sorted(pool - design - guarded)
                     if signature(truth, BASIS) in histories)

    return tuple(sorted(design)), outside(windows), outside(spikes)


def rank(guard, design, query):
    ones = sum(bit(model, query) for model in guard)
    labels = {bit(model, query) for model in guard}
    vetoes = sum(bit(truth, query) not in labels for truth in design)
    return vetoes, min(ones, len(guard) - ones), -query


def select_query(guard, design, queries):
    return max(queries, key=lambda q: rank(guard, design, q))


def design_access(guards, faults):
    libraries = groups(faults)
    scores = {
        site: sum(
            max(rank(version, libraries[reading], q)[0] for q in (*EXISTING, site))
            for reading, version in groups(guards).items()
        )
        for site in PROSPECTIVE
    }
    return max(PROSPECTIVE, key=lambda q: (scores[q], -q)), scores


def make_planner(task, queries):
    return Calibration({
        "models": [[bit(model, w) for w in WORLDS] for model in GUARDED],
        "anchors": list(ANCHORS), "target": TASKS[task],
        "initial_queries": list(BASIS), "adaptive_queries": list(queries),
        "reserve": list(RESERVE), "max_adaptive_reads": int(bool(queries)),
    }, mode="selective")


def task_runner(task, added_site, menus):
    target = checked_bits(TASKS[task], "target")
    baseline = make_planner(task, ())
    compared = make_planner(task, (*EXISTING, added_site))

    @cache
    def observed(readings, query, signal):
        history = [[w, label] for w, label in zip(BASIS, readings, strict=True)]
        if query is None:
            return baseline.recommend(history)
        return compared.recommend(history + [[query, signal]])

    def cell(pool, truth):
        readings = signature(truth, BASIS)
        selected = menus[readings]
        arms = {}
        for arm, query in zip(ARMS, (None, *selected, added_site), strict=True):
            result = observed(readings, query, bit(truth, query) if query is not None else None)
            arms[arm] = [query, result["reads"], int(result["status"] == "inconsistent"),
                         *evaluate(policy(result), ANCHOR_BITS, target, truth, RESERVE)]
        return {"pool": pool, "truth": truth, "task": task, "arms": arms}

    return cell


def run(smoke):
    wall, cpu = perf_counter(), process_time()
    design, windows, spikes = banks()
    if not windows or not spikes or set(BASIS + EXISTING + PROSPECTIVE) & set(RESERVE):
        raise ValueError("invalid pools or overlapping reserve")
    added, scores = design_access(GUARDED, design)
    design_groups = groups(design)
    menus = {
        readings: tuple(select_query(version, design_groups[readings], queries)
                        for queries in (EXISTING, (*EXISTING, added)))
        for readings, version in groups(GUARDED).items()
    }
    pools = {"in_class": GUARDED, "window": windows, "spike": spikes}
    tasks = ("threshold_4",) if smoke else tuple(TASKS)
    rows = []
    for task in tasks:
        evaluate_task = task_runner(task, added, menus)
        rows.extend(evaluate_task(pool, truth) for pool, tables in pools.items()
                    for truth in (tables[:2] if smoke else tables))
    return {
        "scope": "timing sample of frozen cells" if smoke else "Exp 299 complete diagnostic-access suite",
        "worlds": WORLDS, "basis": BASIS, "existing": EXISTING, "prospective": PROSPECTIVE, "reserve": RESERVE,
        "added_site": added, "design_site_scores": scores, "nominal": NOMINAL, "guarded": GUARDED,
        "design": design, "pools": pools, "anchors": ANCHOR_BITS, "tasks": TASKS,
        "arms": ARMS, "arm_columns": ("query", "reads", "veto", "answered_world_mask", "wrong_world_mask"),
        "cells": rows,
        "source_sha256": {
            Path(path).name: sha256(Path(path).read_bytes()).hexdigest()
            for path in (__file__, calibration.__file__, selective.__file__, diagnostics.__file__)
        },
        "wall_seconds": perf_counter() - wall, "cpu_seconds": process_time() - cpu,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    print(json.dumps(run(parser.parse_args().smoke), sort_keys=True))
