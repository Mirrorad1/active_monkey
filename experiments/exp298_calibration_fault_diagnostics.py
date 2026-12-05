"""Exp 298 predeclaration. Can one diagnostic veto hidden sensor faults?

Worlds 0..11. Nominal sensors have threshold 2..7 and optional one
dropout at threshold+1 or +2. Guarded family includes each nominal
table, force position 1 high, force position 11 low, and both.
Deployment uses one anchor and one sensor read, with 11 tasks as in
Exp 296 except odd position spans all 12. The three anchors are odd,
position >=6, and interval [3,8]. Certification uses all 12 worlds.
Initial calibration queries (0,4,8). The diagnostic options are
(2,6,10). Global reserve positions are all odd.

Construct a disjoint design bank by flipping two adjacent bits of
each guarded sensor and excluding guarded tables. Evaluation pools:
force either label on a contiguous three-position window of each
guarded sensor, and flip one odd position of each guarded sensor.
Deduplicate within each pool and remove all guarded or design tables.
Retain evaluation truths compatible with at least one guarded
sensor on (0,4,8); each pool is reported separately. Score all
guarded truths as a positive control, never as outside errors.

Narrow and guarded no-extra arms use the same initial readings.
Four guarded arms each spend one extra read: fixed 6, balanced
model split, generic fault-veto, and task-weighted fault-veto.
A veto is an output absent across all guarded initial models.
Generic maximizes design-bank vetoes among tables consistent with
the initial readings. Task-weighted first maximizes vetoes of
design tables on which the prior guarded decoder errs on any even
world. Ties use generic vetoes, then balanced split, then smallest
query. No reserve outcomes or outside-test truth choose a query.
After the diagnostic, abstain on inconsistent evidence or use the
public selective decoder of the updated compatible set.

Hypothesis: on hidden window faults, task-weighted achieves at
least a 1/10 relative reduction in wrong reserve answers versus
generic (require positive generic wrong count), and loses at most
1/100 of all reserve opportunities in correct answers. Require zero
wrong answers or vetoes in all guarded arms on in-class controls.
Falsifier: any gate fails. INVALID for missing/duplicated cells,
empty outside pools, design/evaluation overlap, reserve calibration
overlap, invalid query count or outcome mask. Reserve-only faults
are a descriptive impossibility check: no legal diagnostic may
veto any initially compatible such truth in the spike pool.
"""


import argparse
from functools import cache
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from time import perf_counter, process_time

from active_loop import calibration
from active_loop.calibration import Calibration, Certificate, bit, checked_bits
from experiments import exp297_calibration_selective_guard as selective
from experiments.exp297_calibration_selective_guard import evaluate


WORLDS = tuple(range(12))
BASIS = (0, 4, 8)
QUERIES = (2, 6, 10)
RESERVE = (1, 3, 5, 7, 9, 11)
EVEN = BASIS + QUERIES
ANCHORS = (
    [w % 2 for w in WORLDS],
    [int(w >= 6) for w in WORLDS],
    [int(3 <= w <= 8) for w in WORLDS],
)
ANCHOR_BITS = tuple(checked_bits(row, "anchor") for row in ANCHORS)
TASKS = {f"threshold_{t}": [int(w >= t) for w in WORLDS] for t in range(2, 9)}
TASKS.update({f"interval_{l}_{l + 4}": [int(l <= w <= l + 4) for w in WORLDS] for l in (2, 3, 4)})
TASKS["odd_position"] = ANCHORS[0]
NOMINAL = tuple(sorted({
    sum(1 << w for w in WORLDS if w >= t and (n == 0 or w != t + n))
    for t, n in product(range(2, 8), (0, 1, 2))
}))
EARLY, LATE = 1 << 1, ~(1 << 11)
GUARDED = tuple(sorted({v for t in NOMINAL for v in (t, t | EARLY, t & LATE, (t | EARLY) & LATE)}))
ARMS = ("narrow", "guard", "fixed", "information", "generic", "task")


def signature(sensor, worlds):
    return tuple(bit(sensor, world) for world in worlds)


@cache
def banks():
    design = {
        truth ^ (3 << start) for truth in GUARDED for start in range(len(WORLDS) - 1)
    } - set(GUARDED)
    windows = {
        shifted
        for truth in GUARDED for start in range(len(WORLDS) - 2)
        for shifted in (truth | (7 << start), truth & ~(7 << start))
    }
    spikes = {truth ^ (1 << world) for truth in GUARDED for world in RESERVE}
    eligible = {signature(truth, BASIS) for truth in GUARDED}
    outside = lambda pool: tuple(
        truth for truth in sorted(pool - design - set(GUARDED))
        if signature(truth, BASIS) in eligible
    )
    return tuple(sorted(design)), outside(windows), outside(spikes)


def select_queries(version, faults, risky):
    ranked = {}
    for query in QUERIES:
        labels = {bit(model, query) for model in version}
        generic = sum(bit(truth, query) not in labels for truth in faults)
        targeted = sum(bit(truth, query) not in labels for truth in risky)
        ones = sum(bit(model, query) for model in version)
        ranked[query] = (targeted, generic, min(ones, len(version) - ones))
    return {
        "fixed": 6,
        "information": max(QUERIES, key=lambda q: (ranked[q][2], -q)),
        "generic": max(QUERIES, key=lambda q: (*ranked[q][1:], -q)),
        "task": max(QUERIES, key=lambda q: (*ranked[q], -q)),
    }


def planner(task, models, budget):
    return Calibration({
        "models": [[bit(model, w) for w in WORLDS] for model in models],
        "anchors": [list(row) for row in ANCHORS], "target": TASKS[task],
        "initial_queries": list(BASIS), "adaptive_queries": list(QUERIES) if budget else [],
        "reserve": list(RESERVE), "max_adaptive_reads": budget,
    }, mode="selective")


def history(readings):
    return [[world, signal] for world, signal in zip(BASIS, readings, strict=True)]


def policy(result):
    raw = result.get("certificate")
    return Certificate(raw["anchor"], tuple(raw["decoder"])) if raw else None


def task_runner(task):
    target = checked_bits(TASKS[task], "target")
    narrow, guard, queried = planner(task, NOMINAL, 0), planner(task, GUARDED, 0), planner(task, GUARDED, 1)
    design, _, _ = banks()

    @cache
    def prepare(readings):
        trace = history(readings)
        current = guard.recommend(trace)
        version = tuple(GUARDED[i] for i in current["remaining_models"])
        if not version:
            raise ValueError("ineligible initial trace")
        faults = tuple(t for t in design if signature(t, BASIS) == readings)
        chosen = policy(current)
        risky = tuple(t for t in faults if evaluate(chosen, ANCHOR_BITS, target, t, EVEN)[1])
        return narrow.recommend(trace), current, select_queries(version, faults, risky)

    @cache
    def after(readings, query, signal):
        return queried.recommend(history(readings) + [[query, signal]])

    def run(truth, pool):
        readings = signature(truth, BASIS)
        base, prior, queries = prepare(readings)
        results = {"narrow": (None, base), "guard": (None, prior)}
        results.update((arm, (q, after(readings, q, bit(truth, q)))) for arm, q in queries.items())
        return {
            "pool": pool, "truth": truth, "task": task,
            "arms": {
                arm: [q, result["reads"], int(result["status"] == "inconsistent"),
                      *evaluate(policy(result), ANCHOR_BITS, target, truth, RESERVE)]
                for arm, (q, result) in results.items()
            },
        }

    return run


def run(smoke):
    wall, cpu = perf_counter(), process_time()
    design, windows, spikes = banks()
    if not windows or not spikes or set(EVEN) & set(RESERVE):
        raise ValueError("invalid test pools or reserve")
    cases = {"in_class": GUARDED, "window": windows, "spike": spikes}
    tasks = ("threshold_4",) if smoke else tuple(TASKS)
    rows = []
    for task in tasks:
        evaluate_task = task_runner(task)
        rows.extend(evaluate_task(truth, pool) for pool, group in cases.items() for truth in (group[:2] if smoke else group))
    return {
        "scope": "timing sample of frozen cells" if smoke else "Exp 298 complete diagnostic suite",
        "worlds": WORLDS, "basis": BASIS, "queries": QUERIES, "reserve": RESERVE,
        "anchors": ANCHOR_BITS, "tasks": TASKS, "nominal": NOMINAL, "guarded": GUARDED,
        "design": design, "pools": cases, "arms": ARMS,
        "arm_columns": ("query", "reads", "veto", "answered_world_mask", "wrong_world_mask"),
        "cells": rows,
        "source_sha256": {
            Path(path).name: sha256(Path(path).read_bytes()).hexdigest()
            for path in (__file__, calibration.__file__, selective.__file__)
        },
        "wall_seconds": perf_counter() - wall, "cpu_seconds": process_time() - cpu,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    print(json.dumps(run(parser.parse_args().smoke), sort_keys=True))
