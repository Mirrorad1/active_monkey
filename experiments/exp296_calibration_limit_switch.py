"""Exp 296 predeclaration. Transfer the finite calibrator to limit switches.

Ten positions 0 through 9. The 18 equally weighted sensor models have a
threshold t in 2..7 and optional dropout at t+1 or t+2. Output is one at
and above the threshold except the selected dropout. Noiseless. Three
one-bit balanced anchors report odd position, position >=5, or 2<=x<=6.
The 11 tasks are activation thresholds 2..8, intervals [2,6], [3,7],
[4,8], and odd position. Policy gets one anchor and one sensor read.

All arms first observe state 0. Only 2,4,6,8 may be queried afterwards.
States 1,3,5,7,9 are a shared reserve across tasks and arms. Certification
covers all ten worlds. Compare task-directed and information-guided
strategies at two adaptive reads, fixed reads 4 and 6, a no-adaptive-read
reference, and all four legal reads as an exhaustive calibration
reference. Read costs include state 0. Both adaptive strategies have
the same stopping rule and access to the same sensor class. Evaluate
the public finite calibrator across all 198 sensor/task pairs.

Hypothesis: task-directed transfer improves the decision/cost tradeoff.
POSITIVE requires both adaptive strategies to have zero reserve errors,
targeted to certify more than the no-adaptive reference, and either
targeted certifies at least 3 additional pairs versus information or
coverage ties and targeted saves at least 1/10 read per pair on average
across all 198 pairs. Falsifier: any conjunct fails. INVALID on missing
or duplicated pairs, unknown/over-budget/repeated queries, inconsistent
in-class evidence, reserve overlap, unbalanced anchors, or any arm with
higher coverage than the exhaustive legal-read reference.
Report separately an out-of-class sensor forced high at reserve state 1,
which preserves every legal calibration response. The shift is descriptive.
"""


import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from time import perf_counter, process_time

from active_loop import calibration
from active_loop.calibration import Calibration


WORLDS = tuple(range(10))
RESERVE = (1, 3, 5, 7, 9)
QUERIES = (2, 4, 6, 8)
PARAMETERS = tuple(product(range(2, 8), (0, 1, 2)))
MODELS = [
    [int(world >= threshold and (offset == 0 or world != threshold + offset)) for world in WORLDS]
    for threshold, offset in PARAMETERS
]
ANCHORS = [
    [world % 2 for world in WORLDS],
    [int(world >= 5) for world in WORLDS],
    [int(2 <= world <= 6) for world in WORLDS],
]
TASKS = {f"threshold_{threshold}": [int(w >= threshold) for w in WORLDS] for threshold in range(2, 9)}
TASKS.update({
    f"interval_{lower}_{lower + 4}": [int(lower <= w <= lower + 4) for w in WORLDS]
    for lower in (2, 3, 4)
})
TASKS["odd_position"] = ANCHORS[0]
ARMS = ("targeted", "information", "fixed", "no_adaptive", "all_legal")


def config(task: str, initial: tuple[int, ...] = (0,), budget: int = 2) -> dict:
    return {
        "models": MODELS,
        "anchors": ANCHORS,
        "target": TASKS[task],
        "initial_queries": list(initial),
        "adaptive_queries": list(QUERIES) if budget else [],
        "reserve": list(RESERVE),
        "max_adaptive_reads": budget,
    }


def public_planners(task: str) -> dict:
    adaptive = Calibration(config(task))
    return {
        "targeted": adaptive,
        "information": adaptive,
        "fixed": Calibration(config(task, (0, 4, 6), 0)),
        "no_adaptive": Calibration(config(task, (0,), 0)),
        "all_legal": Calibration(config(task, (0, *QUERIES), 0)),
    }


def concise(result: dict) -> dict:
    fields = ("status", "observations", "reads", "remaining_models", "reserve_errors", "true_model_in_class")
    return {field: result[field] for field in fields} | {"certificate": result.get("certificate")}


def cell(index: int, task: str, planners: dict) -> dict:
    truth = MODELS[index]
    shifted = truth.copy()
    shifted[1] = 1
    runs = {}
    for arm, planner in planners.items():
        strategy = "information" if arm == "information" else "targeted"
        nominal = concise(planner.simulate(truth, strategy))
        forced_high = concise(planner.simulate(shifted, strategy))
        if not nominal["true_model_in_class"] or forced_high["true_model_in_class"]:
            raise ValueError("incorrect shift construction")
        if nominal["status"] == "inconsistent" or nominal["observations"] != forced_high["observations"]:
            raise ValueError("inconsistent evidence or shift affected a calibration reading")
        runs[arm] = nominal | {"shifted_reserve_errors": forced_high["reserve_errors"]}
    return {"model": index, "task": task, "arms": runs}


def run(smoke: bool) -> dict:
    wall, cpu = perf_counter(), process_time()
    if any(sum(anchor) != len(WORLDS) // 2 for anchor in ANCHORS):
        raise ValueError("unbalanced anchor")
    tasks = ("threshold_5",) if smoke else tuple(TASKS)
    models = (0, 11) if smoke else range(len(MODELS))
    cells = []
    for task in tasks:
        planners = public_planners(task)
        cells.extend(cell(index, task, planners) for index in models)
    return {
        "scope": "timing sample of frozen cells" if smoke else "Exp 296 complete positional suite",
        "worlds": WORLDS, "reserve": RESERVE, "queries": QUERIES,
        "parameters": PARAMETERS, "models": MODELS, "anchors": ANCHORS, "tasks": TASKS,
        "arms": ARMS, "cells": cells,
        "source_sha256": {
            Path(path).name: sha256(Path(path).read_bytes()).hexdigest()
            for path in (__file__, calibration.__file__)
        },
        "wall_seconds": perf_counter() - wall, "cpu_seconds": process_time() - cpu,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    print(json.dumps(run(parser.parse_args().smoke), sort_keys=True))
