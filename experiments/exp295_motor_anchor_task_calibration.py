"""Exp 295 predeclaration. Calibrate for decisions that depend on cross-talk.

Keep Exp 294's 112 sensor truths, original 17 tasks and reserve worlds
(0,3,5,6,9,10,12). Add 18 equally weighted pair tasks: for each of the
six pairs use its AND and its AND XOR each one of the other two facts.
Run all 3920 sensor-task cells. Each controller may use one known motor
fact and one binary sensor read at deployment. Certificates cover all
16 worlds. Task is known when choosing the calibration schedule.

All calibration arms first read basis states 1,2,4,8. Legal extra reads
are 7,11,13,14,15. Detection reads 15 and stops. Full identification
uses the three triples 7,11,13, then stops. Exact reference sees the
true sensor at deployment and uses the same anchor and observation.
Targeted and information arms each have at most three extra reads.
Both stop immediately if a common valid policy exists or no consistent
sensor could support the task even if known. Information chooses the
split maximizing its smaller child, ties by smallest query. Targeted
uses dynamic programming to maximize the count of certifiable sensor
truths at the remaining horizon, ties by minimizing total reads over
the surviving uniform sensor hypotheses, then by smallest query. Both
use only calibration results to select a policy. Score coverage and
the reads used, including the four basis reads for every paid arm.

Hypothesis: on pair tasks full identification exceeds detection by
at least 1/10 of the exact-feasible pair cells. Targeted matches exact
coverage in every cell and saves at least 1/10 mean read versus
information on the exact-feasible pair cells. Require information
also reaches exact coverage there to interpret this as a matched cost
comparison. POSITIVE if all gates pass and no false reserve action
in any arm. Falsifier: any gate fails. INVALID for missing or duplicate
cells, reserve overlap, unknown query, response or belief inconsistency,
or budget violation. Retain the original tasks as a descriptive cohort.
"""


import argparse
from dataclasses import dataclass
from functools import cache, reduce
from hashlib import sha256
from itertools import product
import json
from operator import and_, or_
from pathlib import Path
from time import perf_counter, process_time

from experiments import exp294_motor_anchor_joint_calibration as joint
from experiments.exp294_motor_anchor_joint_calibration import (
    FACTS, FULL, NOMINAL, RESERVE, TARGETS, TERMS, WORLDS, bit, fit, parity, sensor, table,
)


QUERIES = (7, 11, 13, 14, 15)
PAIR_SPECS = tuple(
    (term, extra)
    for term in TERMS[1:]
    for extra in (0, *(fact for fact in FACTS if not term & fact))
)
PAIR_TASKS = tuple(range(len(TARGETS) + 1, len(TARGETS) + len(PAIR_SPECS) + 1))
TASKS = TARGETS + PAIR_TASKS


@cache
def target_tables() -> tuple[int, ...]:
    original = tuple(table(lambda world: joint.answer(world, target)) for target in TARGETS)
    extended = tuple(joint.INTERACTIONS[term] ^ NOMINAL[extra] for term, extra in PAIR_SPECS)
    return original + extended


@cache
def exact_policy(version: tuple[int, ...], task: int) -> tuple | None:
    if task in TARGETS:
        return joint.policy(version, task)
    high_output = reduce(or_, version)
    low_output = FULL ^ reduce(and_, version)
    positive = target_tables()[task - 1]
    for anchor in FACTS:
        high_anchor = NOMINAL[anchor]
        outcomes = []
        for by_anchor, by_output in product((FULL ^ high_anchor, high_anchor), (low_output, high_output)):
            support = by_anchor & by_output
            yes = support & positive
            if yes and yes != support:
                break
            outcomes.append(int(bool(yes)) if support else None)
        else:
            return anchor, tuple(outcomes)
    return None


def claim(truth: int, task: int, policy: tuple | None) -> tuple[int, int]:
    if policy is None:
        return 0, 0
    anchor, outcomes = policy
    expected = target_tables()[task - 1]
    wrong = any(
        outcomes[2 * parity(world, anchor) + bit(truth, world)] != bit(expected, world)
        for world in RESERVE
    )
    return 1, int(wrong)


@cache
def partitions(version: tuple[int, ...], query: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    return (
        tuple(model for model in version if not bit(model, query)),
        tuple(model for model in version if bit(model, query)),
    )


@cache
def terminal(version: tuple[int, ...], task: int) -> int | None:
    if exact_policy(version, task) is not None:
        return len(version)
    if not any(exact_policy((model,), task) is not None for model in version):
        return 0
    return None


@dataclass(frozen=True)
class Decision:
    certified: int
    reads: int
    query: int | None


@cache
def decision(version: tuple[int, ...], task: int, remaining: int) -> Decision:
    done = terminal(version, task)
    if done is not None:
        return Decision(done, 0, None)
    if not remaining:
        return Decision(0, 0, None)
    candidates = []
    for query in QUERIES:
        left, right = partitions(version, query)
        if not left or not right:
            continue
        one = decision(left, task, remaining - 1)
        two = decision(right, task, remaining - 1)
        candidates.append(Decision(
            one.certified + two.certified,
            len(version) + one.reads + two.reads,
            query,
        ))
    return min(candidates, key=lambda choice: (-choice.certified, choice.reads, choice.query))


def adaptive(truth: int, version: tuple[int, ...], task: int, method: str) -> tuple:
    trace = []
    for remaining in (3, 2, 1):
        if terminal(version, task) is not None:
            break
        if method == "targeted":
            query = decision(version, task, remaining).query
        else:
            query = max(QUERIES, key=lambda q: (min(map(len, partitions(version, q))), -q))
        if query not in QUERIES:
            raise ValueError("invalid calibration query")
        signal = bit(truth, query)
        updated = partitions(version, query)[signal]
        if truth not in updated or len(updated) >= len(version):
            raise ValueError("non-informative or inconsistent query")
        trace.append((query, signal))
        version = updated
    return len(FACTS) + len(trace), *claim(truth, task, exact_policy(version, task)), tuple(trace)


def cell(linear: int, term: int, task: int) -> dict:
    truth = sensor(linear, term)
    prior = fit(truth, FACTS)
    detector = fit(truth, FACTS + (15,))
    full = fit(truth, FACTS + (7, 11, 13))
    if truth not in prior or truth not in detector or full != (truth,):
        raise ValueError("invalid initial calibration versions")
    arms = {
        "detection": (5, *claim(truth, task, exact_policy(detector, task))),
        "full": (7, *claim(truth, task, exact_policy(full, task))),
        "exact": (None, *claim(truth, task, exact_policy((truth,), task))),
        "information": adaptive(truth, prior, task, "information"),
        "targeted": adaptive(truth, prior, task, "targeted"),
    }
    return {"linear": linear, "term": term, "task": task, "arms": arms}


def run(smoke: bool) -> dict:
    wall, cpu = perf_counter(), process_time()
    if set(FACTS + QUERIES) & set(RESERVE):
        raise ValueError("calibration overlaps reserve")
    cases = ((0, 3, 18), (7, 0, 17)) if smoke else product(WORLDS, TERMS, TASKS)
    cells = [cell(*case) for case in cases]
    return {
        "scope": "timing sample of frozen cells" if smoke else "Exp 295 complete paired suite",
        "worlds": WORLDS, "facts": FACTS, "terms": TERMS, "reserve": RESERVE,
        "queries": QUERIES, "original_tasks": TARGETS, "pair_tasks": PAIR_TASKS,
        "pair_specs": PAIR_SPECS, "answer_tables": target_tables(),
        "arm_columns": ("reads", "certified", "wrong_reserve", "adaptive_trace_if_present"),
        "cells": cells,
        "source_sha256": {
            Path(path).name: sha256(Path(path).read_bytes()).hexdigest()
            for path in (__file__, joint.__file__)
        },
        "wall_seconds": perf_counter() - wall, "cpu_seconds": process_time() - cpu,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    print(json.dumps(run(parser.parse_args().smoke), sort_keys=True))
