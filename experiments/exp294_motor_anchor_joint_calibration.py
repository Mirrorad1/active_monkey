"""Exp 294 predeclaration. Joint-state panels under sparse cross-talk.

Use four binary motor facts, one binary probe, and a one-bit motor anchor.
A sensor is any homogeneous parity plus zero or one two-fact AND term
(XOR). All 16 parities x 7 interaction choices are both truth bank and
model class. The controller knows its task and selects one anchor before
deployment. Tasks are the 15 nonzero parities, four-way AND, and at least
three active facts. Evaluate the policy on the fixed reserve (0,3,5,6,9,10,12).
Certification includes all 16 worlds, including calibration states.

Every panel first observes basis states (1,2,4,8). The remaining three
observations are: repeated basis (1,2,4); detection (15 and two triples);
or separating (all three triples containing a specified center bit).
Pair each of four centers with each omission of one of its three
triples from the detector. This gives 12 matched panels per truth,
1344 paired cells, with repeat/paired designs weighted equally.
The exact known-sensor reference sees the true model at deployment but
still uses the same anchor and single probe. For the diagnostic only,
retain the separating panel after its first two ascending triples
(six observations in total).

Hypothesis: equal-cost separating panels improve safe decision coverage
by at least 1/17 over EACH comparator in the primary 1344 cells, with
zero reserve false claims in all arms. Also require every separating
version space to be a singleton and its coverage to equal the exact
known-sensor reference, and at least one nonsingleton detector. Falsifier:
any of these conjuncts fails. Otherwise POSITIVE. INVALID for missing
or duplicated cells, unequal primary budgets, reserve overlap, missing
truth in a fitted version, or a primary false mask outside its claims.
The six-observation diagnostic counts coverage gains before unique
sensor identification. Treat those gains as descriptive. The
guarantee is conditional on this supplied finite model class.
"""


import argparse
from functools import cache, reduce
from hashlib import sha256
from itertools import combinations, product
import json
from operator import and_, or_
from pathlib import Path
from time import perf_counter, process_time

from experiments import exp293_motor_anchor_allocation as allocation
from experiments.exp293_motor_anchor_allocation import bit, parity


WORLDS = tuple(range(16))
FACTS = (1, 2, 4, 8)
RESERVE = (0, 3, 5, 6, 9, 10, 12)
TARGETS = tuple(range(1, 18))
TERMS = (0, *sorted(a | b for a, b in combinations(FACTS, 2)))
ARMS = ("basis", "detection", "separating", "exact", "two_joint")


def table(predicate) -> int:
    return sum(1 << world for world in WORLDS if predicate(world))


NOMINAL = tuple(table(lambda world: parity(world, mask)) for mask in WORLDS)
INTERACTIONS = {term: table(lambda world: bool(term) and world & term == term) for term in TERMS}
FULL = (1 << len(WORLDS)) - 1


def sensor(linear: int, term: int) -> int:
    return NOMINAL[linear] ^ INTERACTIONS[term]


SENSORS = tuple(sensor(linear, term) for linear, term in product(WORLDS, TERMS))


def panels() -> tuple:
    bank = []
    for center in FACTS:
        triples = tuple(world for world in WORLDS if world.bit_count() == 3 and world & center)
        for omitted in triples:
            detection = (15, *(world for world in triples if world != omitted))
            bank.append((FACTS + (1, 2, 4), FACTS + detection, FACTS + triples, FACTS + triples[:2]))
    return tuple(bank)


PANELS = panels()


def fit(truth: int, panel: tuple[int, ...]) -> tuple[int, ...]:
    return allocation.fit((truth,), (tuple(sorted(set(panel))),), SENSORS)[0]


def answer(world: int, target: int) -> int:
    if target <= 15:
        return parity(world, target)
    return int(world.bit_count() >= (4 if target == 16 else 3))


@cache
def policy(version: tuple[int, ...], target: int) -> tuple[int, tuple] | None:
    if not version:
        raise ValueError("empty fitted version")
    possible_high = reduce(or_, version)
    possible_low = FULL ^ reduce(and_, version)
    positive = table(lambda world: answer(world, target))
    for anchor in FACTS:
        high = NOMINAL[anchor]
        outcomes = []
        for anchor_support, probe_support in product((FULL ^ high, high), (possible_low, possible_high)):
            support = anchor_support & probe_support
            yes = support & positive
            if yes and yes != support:
                break
            outcomes.append(int(bool(yes)) if support else None)
        else:
            return anchor, tuple(outcomes)
    return None


def score(
    truth: int, policies: tuple[tuple | None, ...], tasks: tuple[int, ...] = TARGETS,
) -> tuple[int, int]:
    coverage = wrong = 0
    for position, (tree, task) in enumerate(zip(policies, tasks, strict=True)):
        if tree is None:
            continue
        flag = 1 << position
        anchor, outcomes = tree
        coverage |= flag
        if any(
            outcomes[2 * parity(world, anchor) + bit(truth, world)] != answer(world, task)
            for world in RESERVE
        ):
            wrong |= flag
    return coverage, wrong


def cell(linear: int, term: int, design: int) -> dict:
    truth = sensor(linear, term)
    basis, detector, separator, early = PANELS[design]
    versions = (
        fit(truth, basis), fit(truth, detector), fit(truth, separator), (truth,), fit(truth, early),
    )
    if any(truth not in version for version in versions):
        raise ValueError("truth missing from version")
    arms = {
        arm: score(truth, tuple(policy(version, target) for target in TARGETS))
        for arm, version in zip(ARMS, versions, strict=True)
    }
    return {"linear": linear, "term": term, "design": design, "sizes": tuple(map(len, versions)), "arms": arms}


def run(smoke: bool) -> dict:
    wall, cpu = perf_counter(), process_time()
    for basis, detector, separator, early in PANELS:
        if any(len(panel) != 7 for panel in (basis, detector, separator)) or len(early) != 6:
            raise ValueError("unequal budget")
        if set(basis + detector + separator) & set(RESERVE):
            raise ValueError("calibration overlaps reserve")
    cases = ((1, TERMS[-1], 0), (7, 0, 9)) if smoke else product(WORLDS, TERMS, range(len(PANELS)))
    cells = [cell(*case) for case in cases]
    return {
        "scope": "timing sample of frozen cells" if smoke else "Exp 294 complete paired suite",
        "worlds": WORLDS, "facts": FACTS, "terms": TERMS, "reserve": RESERVE,
        "panels": PANELS, "arms": ARMS, "targets": TARGETS, "arm_columns": ("certified_mask", "wrong_reserve_mask"),
        "nominal_tables": NOMINAL, "interaction_tables": INTERACTIONS,
        "cells": cells,
        "source_sha256": {
            Path(path).name: sha256(Path(path).read_bytes()).hexdigest()
            for path in (__file__, allocation.__file__)
        },
        "wall_seconds": perf_counter() - wall, "cpu_seconds": process_time() - cpu,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    print(json.dumps(run(parser.parse_args().smoke), sort_keys=True))
