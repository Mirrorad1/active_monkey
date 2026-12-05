"""Exp 300 predeclaration. Layout and read-policy frontiers on disjoint faults.

Keep Exp 299's sixteen worlds, guarded and nominal sensors, 12 tasks,
anchors, basis, existing/prospective read sites and common reserve.
Start with the same four basis readings. Each compared policy gets
one extra read and uses the public selective decoder, or abstains
entirely on a veto.

Use Exp 299's adjacent two-bit flips as the layout and policy design
bank. Use guarded tables with bits at distance two flipped as a
second, penalty-calibration bank. Remove guarded/design tables from
the second bank. Use the previous hidden windows and spikes as test
pools after removing all penalty-calibration tables. Deduplicate
each bank and restrict all outside banks to guarded-compatible basis
readings. Design and penalty stages score all even worlds only.
Test scores the common reserve. Report complete-access ambiguity
(total fault tables whose full legal signature matches a guarded
table) for each layout, independently of one-read coverage.

For each layout (existing and existing plus each candidate), train a
separate per-task/basis-history query for penalties 0,1,2,4,8,16.
Choose maximum design correct minus penalty times design wrong;
tie by fewer wrong, more correct, then smallest query. Aggregate and
retain correct, wrong and abstentions on both design banks. Choose the
added site maximizing design utility at penalty 4, then minimizing
design wrong, then lowest site. For existing-only and selected expanded
layout separately, choose the trained penalty maximizing utility
(correct minus four times wrong) on the second bank, then fewer wrong,
then lowest penalty. Freeze both choices before scoring the test pools.
Compare also to the original Exp 299 design-veto site and read rule.

Hypothesis: on window faults the selected expanded policy has at least
a 1/10 relative reduction in wrong reserve answers vs tuned existing-only
(require positive old errors) and loses at most 1/100 of all window
opportunities in correct answers. Require zero control errors/vetoes
for all guarded arms. Falsifier: any failed gate. INVALID for
missing/duplicate cells, non-disjoint design/calibration/test banks,
empty outside pools, reserve overlap, invalid masks, or unequal reads.
Window and spike outcomes stay stratified. Frontiers are the
finite penalty-grid tradeoffs; no complete Pareto coverage is presumed.
"""


import argparse
from functools import cache
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter, process_time

from active_loop import calibration
from active_loop.calibration import bit, checked_bits
from experiments import exp299_calibration_diagnostic_access as access
from experiments.exp297_calibration_selective_guard import evaluate
from experiments.exp298_calibration_fault_diagnostics import policy, signature


PENALTIES = (0, 1, 2, 4, 8, 16)
RISK_WEIGHT = 4
DESIGN_WORLDS = tuple(world for world in access.WORLDS if world % 2 == 0)
ARMS = ("existing", "expanded", "generic")


@cache
def banks():
    design, windows, spikes = access.banks()
    existing = set(design) | set(access.GUARDED)
    histories = set(access.groups(access.GUARDED))
    penalty = tuple(sorted({
        altered
        for truth in access.GUARDED
        for start in range(len(access.WORLDS) - 2)
        if (altered := truth ^ (5 << start)) not in existing
        and signature(altered, access.BASIS) in histories
    }))
    tuning = set(penalty)
    eligible_design = tuple(t for t in design if signature(t, access.BASIS) in histories)
    return eligible_design, penalty, tuple(t for t in windows if t not in tuning), tuple(t for t in spikes if t not in tuning)


def utility(score, penalty=RISK_WEIGHT):
    correct, wrong, _ = score
    return correct - penalty * wrong


def query_by_cost(table, penalty):
    return max(table, key=lambda q: (utility(table[q], penalty), -table[q][1], table[q][0], -q))


def choose_penalty(scores):
    return max(scores, key=lambda p: (utility(scores[p]), -scores[p][1], -p))


def task_evaluator(task):
    planner = access.make_planner(task, access.EXISTING + access.PROSPECTIVE)
    target = checked_bits(access.TASKS[task], "task")

    @cache
    def observed(readings, query, signal):
        history = [[world, label] for world, label in zip(access.BASIS, readings, strict=True)]
        return planner.recommend(history + [[query, signal]])

    def evaluate_sensor(truth, query, worlds):
        result = observed(signature(truth, access.BASIS), query, bit(truth, query))
        answered, wrong = evaluate(policy(result), access.ANCHOR_BITS, target, truth, worlds)
        return query, result["reads"], int(result["status"] == "inconsistent"), answered, wrong

    return evaluate_sensor


def outcome_counts(raw, world_count):
    answers, wrong = (mask.bit_count() for mask in raw[-2:])
    return answers - wrong, wrong, world_count - answers


def aggregate(scores):
    totals = [0, 0, 0]
    for score in scores:
        for index, value in enumerate(score):
            totals[index] += value
    return tuple(totals)


def score_queries(evaluators, faults):
    pools = access.groups(faults)
    return {
        task: {
            reading: {
                q: aggregate(outcome_counts(evaluate_sensor(truth, q, DESIGN_WORLDS), len(DESIGN_WORLDS))
                             for truth in pools[reading])
                for q in access.EXISTING + access.PROSPECTIVE
            }
            for reading in access.groups(access.GUARDED)
        }
        for task, evaluate_sensor in evaluators.items()
    }


def fit_frontier(layouts, design, penalty_bank):
    frontier, policies = {}, {}
    for layout, queries in layouts.items():
        frontier[layout], policies[layout] = {}, {}
        for weight in PENALTIES:
            selected = {
                (task, reading): query_by_cost({q: block[q] for q in queries}, weight)
                for task, histories in design.items() for reading, block in histories.items()
            }
            policies[layout][weight] = selected
            frontier[layout][weight] = {
                "design": aggregate(design[task][reading][q] for (task, reading), q in selected.items()),
                "penalty_calibration": aggregate(
                    penalty_bank[task][reading][q] for (task, reading), q in selected.items()
                ),
                "queries": [[task, reading, q] for (task, reading), q in selected.items()],
            }
    return frontier, policies


def ambiguity(layout, pool):
    legal = access.BASIS + layout
    guarded = {signature(model, legal) for model in access.GUARDED}
    return sum(signature(truth, legal) in guarded for truth in pool)


def run(smoke):
    wall, cpu = perf_counter(), process_time()
    design, penalty_bank, windows, spikes = banks()
    if not all((design, penalty_bank, windows, spikes)) or set(DESIGN_WORLDS) & set(access.RESERVE):
        raise ValueError("invalid outside bank or overlapping score states")
    layouts = {0: access.EXISTING} | {q: (*access.EXISTING, q) for q in access.PROSPECTIVE}
    evaluators = {task: task_evaluator(task) for task in access.TASKS}
    design_scores = score_queries(evaluators, design)
    penalty_scores = score_queries(evaluators, penalty_bank)
    frontier, policies = fit_frontier(layouts, design_scores, penalty_scores)
    added = max(access.PROSPECTIVE, key=lambda site: (
        utility(frontier[site][RISK_WEIGHT]["design"]), -frontier[site][RISK_WEIGHT]["design"][1], -site,
    ))
    chosen_penalties = {layout: choose_penalty({
        weight: row["penalty_calibration"] for weight, row in frontier[layout].items()
    }) for layout in (0, added)}
    generic_site, generic_site_scores = access.design_access(access.GUARDED, design)
    design_by_trace = access.groups(design)
    generic_queries = {
        reading: access.select_query(version, design_by_trace[reading], layouts[generic_site])
        for reading, version in access.groups(access.GUARDED).items()
    }

    pools = {"in_class": access.GUARDED, "window": windows, "spike": spikes}
    rows = []
    for name, truths in pools.items():
        for truth in (truths[:2] if smoke else truths):
            reading = signature(truth, access.BASIS)
            for task, evaluate_sensor in evaluators.items():
                key = task, reading
                selections = (
                    policies[0][chosen_penalties[0]][key],
                    policies[added][chosen_penalties[added]][key],
                    generic_queries[reading],
                )
                arms = {arm: evaluate_sensor(truth, query, access.RESERVE)
                        for arm, query in zip(ARMS, selections, strict=True)}
                rows.append({"pool": name, "truth": truth, "task": task, "arms": arms})
    return {
        "scope": "timing sample of frozen cells" if smoke else "Exp 300 complete layout frontier suite",
        "worlds": access.WORLDS, "basis": access.BASIS, "reserve": access.RESERVE, "design_worlds": DESIGN_WORLDS,
        "guarded": access.GUARDED, "anchors": access.ANCHOR_BITS, "tasks": access.TASKS,
        "design_bank": design, "penalty_bank": penalty_bank, "pools": pools,
        "layouts": layouts, "design_penalty": RISK_WEIGHT, "penalties": PENALTIES, "frontier": frontier,
        "ambiguity": {layout: {name: ambiguity(sites, pool) for name, pool in pools.items()}
                      for layout, sites in layouts.items()},
        "selected_layout": added, "chosen_penalties": chosen_penalties,
        "generic_site": generic_site, "generic_site_scores": generic_site_scores,
        "arms": ARMS, "arm_columns": ("query", "reads", "veto", "answered_world_mask", "wrong_world_mask"),
        "cells": rows,
        "source_sha256": {
            Path(path).name: sha256(Path(path).read_bytes()).hexdigest()
            for path in (__file__, calibration.__file__, access.__file__)
        },
        "wall_seconds": perf_counter() - wall, "cpu_seconds": process_time() - cpu,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    print(json.dumps(run(parser.parse_args().smoke), sort_keys=True))
