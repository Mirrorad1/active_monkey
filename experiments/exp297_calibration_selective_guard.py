"""Exp 297 predeclaration. Selective decisions under bounded sensor faults.

Use the Exp 296 limit switches and 11 tasks. For each of the 18 base
truths audit four deployment scenarios: clean, force state 1 high,
force state 9 low, and both. The guarded space is the union of these
sensor tables, deduplicated. All variants have the same even-position
calibration responses as their own clean model. All arms use one
supplied binary anchor and one deployment read. Shared holdout states
are 1,3,5,7,9, with all ten worlds used for planning and certification.

All arms start with a read at state 0. Nominal full, guarded full, and
guarded selective each also read 4 and 6. Full arms use the finite
calibrator and abstain on the whole task when they lack a certificate.
Selective arms answer just when their observation branch has one answer
across all compatible model/world pairs. Choose the anchor maximizing
total answerable worlds across uniformly weighted distinct consistent
sensor tables, ties in anchor order. Report the prior selective
reference after only the state-0 check. Adaptive selective can instead
read up to two of 2,4,6,8, optimizing total safe answered worlds over
the same uniform version prior, then total reads, then lower query.
Include stopping now as a legal action and retain the static decoder
chosen by the same selective rule. The planner scores all ten states.

Hypothesis 1: fixed selective improves answered reserve fraction by
at least 1/10 over guarded full with zero errors in both guarded arms;
nominal full has at least one modeled-shift error. Hypothesis 2:
adaptive selective matches or exceeds fixed selective reserve coverage
while saving at least 1/10 read averaged over 198 base-model/task cells,
with zero modeled errors. Falsifier: any failed conjunct rejects its
hypothesis. POSITIVE if both pass, MIXED if one passes, NEGATIVE otherwise.
INVALID for missing/duplicate cells/scenarios, overlap, inconsistent
models, query/budget violations, or errors not a subset of answers.
Report separately a bit flip at state 5, restricted to sensor tables
outside the guarded class. This fifth scenario is descriptive.
"""


import argparse
from dataclasses import asdict, dataclass
from functools import cache
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from time import perf_counter, process_time

from active_loop import calibration
from active_loop.calibration import Calibration, Certificate, bit, checked_bits
from experiments import exp296_calibration_limit_switch as switches


WORLD_COUNT = len(switches.WORLDS)
NOMINAL = tuple(checked_bits(row, "model") for row in switches.MODELS)
ANCHORS = tuple(checked_bits(row, "anchor") for row in switches.ANCHORS)
FAULTS = ("clean", "early_high", "late_low", "both")
PAID = (0, 4, 6)
ARMS = ("nominal_full", "guard_full", "selective_prior", "selective_fixed", "selective_adaptive")


def variants(truth: int) -> tuple[int, ...]:
    early = 1 << 1
    late = ~(1 << 9)
    return truth, truth | early, truth & late, (truth | early) & late


GUARDED = tuple(sorted({variant for truth in NOMINAL for variant in variants(truth)}))


@dataclass(frozen=True)
class Decision:
    covered: int
    reads: int
    query: int | None


class Selective:
    def __init__(self, models, anchors, target, width, queries):
        self.models = models
        self.anchors = anchors
        self.target = target
        self.width = width
        self.queries = queries

    @cache
    def branches(self, sensor: int, anchor: int) -> tuple[int, ...]:
        return tuple(2 * bit(anchor, world) + bit(sensor, world) for world in range(self.width))

    @cache
    def policy(self, version: tuple[int, ...]) -> Certificate:
        best = None
        best_count = -1
        for index, anchor in enumerate(self.anchors):
            possible = [set() for _ in range(4)]
            for model in version:
                for world, branch in enumerate(self.branches(model, anchor)):
                    possible[branch].add(bit(self.target, world))
            decoder = tuple(answers.pop() if len(answers) == 1 else None for answers in possible)
            count = sum(
                decoder[branch] is not None
                for model in version for branch in self.branches(model, anchor)
            )
            if count > best_count:
                best, best_count = Certificate(index, decoder), count
        return best

    @staticmethod
    def observe(version, query, signal):
        return tuple(model for model in version if bit(model, query) == signal)

    @cache
    def decision(self, version, remaining) -> Decision:
        certificate = self.policy(version)
        covered = sum(
            certificate.decoder[branch] is not None
            for model in version for branch in self.branches(model, self.anchors[certificate.anchor])
        )
        options = [Decision(covered, 0, None)]
        if remaining:
            for query in self.queries:
                low = self.observe(version, query, 0)
                high = self.observe(version, query, 1)
                if not low or not high:
                    continue
                one = self.decision(low, remaining - 1)
                two = self.decision(high, remaining - 1)
                options.append(Decision(one.covered + two.covered, len(version) + one.reads + two.reads, query))
        return min(options, key=lambda choice: (-choice.covered, choice.reads, choice.query or 0))


def evaluate(certificate, anchors, target, truth, worlds) -> tuple[int, int]:
    answered = errors = 0
    if certificate is not None:
        anchor = anchors[certificate.anchor]
        for world in worlds:
            answer = certificate.decoder[2 * bit(anchor, world) + bit(truth, world)]
            if answer is not None:
                answered |= 1 << world
                if answer != bit(target, world):
                    errors |= 1 << world
    return answered, errors


def observations(truth, queries):
    return [[query, bit(truth, query)] for query in queries]


def full_planner(task, models):
    case = switches.config(task, PAID, 0)
    case["models"] = [[bit(model, world) for world in switches.WORLDS] for model in models]
    return Calibration(case)


def full_policy(planner, history):
    result = planner.recommend(history)
    if result["status"] == "inconsistent":
        raise ValueError("in-class full arm encountered inconsistent evidence")
    chosen = result.get("certificate")
    return Certificate(chosen["anchor"], tuple(chosen["decoder"])) if chosen else None


def cell(index, task, planner, nominal_full, guard_full) -> dict:
    truth = NOMINAL[index]
    prior_history = observations(truth, (0,))
    fixed_history = observations(truth, PAID)
    initial_version = planner.observe(GUARDED, 0, prior_history[0][1])
    fixed_version = initial_version
    for query, signal in fixed_history[1:]:
        fixed_version = planner.observe(fixed_version, query, signal)
    trace = prior_history.copy()
    adaptive_version = initial_version
    for remaining in (2, 1):
        query = planner.decision(adaptive_version, remaining).query
        if query is None:
            break
        signal = bit(truth, query)
        trace.append([query, signal])
        adaptive_version = planner.observe(adaptive_version, query, signal)

    variants_of_truth = variants(truth)
    for version in (initial_version, fixed_version, adaptive_version):
        if any(candidate not in version for candidate in variants_of_truth):
            raise ValueError("truth variant filtered out by calibration")
    arms = {
        "nominal_full": (fixed_history, full_policy(nominal_full, fixed_history)),
        "guard_full": (fixed_history, full_policy(guard_full, fixed_history)),
        "selective_prior": (prior_history, planner.policy(initial_version)),
        "selective_fixed": (fixed_history, planner.policy(fixed_version)),
        "selective_adaptive": (trace, planner.policy(adaptive_version)),
    }
    outside = truth ^ (1 << 5)
    return {
        "model": index,
        "task": task,
        "arms": {
            arm: {
                "reads": len(history),
                "observations": history,
                "certificate": asdict(policy) if policy is not None else None,
                "outcomes": tuple(
                    evaluate(policy, ANCHORS, planner.target, variant, switches.RESERVE)
                    for variant in variants_of_truth
                ),
                "outside": (
                    evaluate(policy, ANCHORS, planner.target, outside, switches.RESERVE)
                    if outside not in GUARDED else None
                ),
            }
            for arm, (history, policy) in arms.items()
        },
    }


def run(smoke):
    wall, cpu = perf_counter(), process_time()
    tasks = ("threshold_4",) if smoke else tuple(switches.TASKS)
    indices = (2, 9) if smoke else range(len(NOMINAL))
    rows = []
    for task in tasks:
        target = checked_bits(switches.TASKS[task], "task")
        planner = Selective(GUARDED, ANCHORS, target, WORLD_COUNT, switches.QUERIES)
        nominal = full_planner(task, NOMINAL)
        guarded = full_planner(task, GUARDED)
        rows.extend(cell(index, task, planner, nominal, guarded) for index in indices)
    return {
        "scope": "timing sample of frozen cells" if smoke else "Exp 297 complete guarded suite",
        "worlds": switches.WORLDS, "queries": switches.QUERIES, "reserve": switches.RESERVE,
        "anchors": ANCHORS, "tasks": switches.TASKS, "nominal": NOMINAL, "guarded": GUARDED,
        "arms": ARMS, "scenarios": FAULTS, "outcome_columns": ("answered_world_mask", "wrong_world_mask"),
        "cells": rows,
        "source_sha256": {
            Path(path).name: sha256(Path(path).read_bytes()).hexdigest()
            for path in (__file__, switches.__file__, calibration.__file__)
        },
        "wall_seconds": perf_counter() - wall, "cpu_seconds": process_time() - cpu,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    print(json.dumps(run(parser.parse_args().smoke), sort_keys=True))
