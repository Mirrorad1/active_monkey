"""Exp 293 predeclaration. Matched-budget motor-probe calibration allocation.

Primary truth bank is all 64 ordered parity sensor pairs on three binary
facts. Adapt Exp 292's task-informed choice among one-bit anchors, nine
Boolean tasks, two-probe budget, and locked and open availability modes.
Use 12 paired panel designs, the six permutations of basis states (a,b,c)
=(1,2,4) crossed with both probe orderings. Concentration panels are
((a,b,c),(a,)); split panels are ((a,b),(a,c)). Each arm receives four
labels, one each from b and c and two from a. Deployment uses the same
five untouched worlds (0,3,5,6,7) in every cell. Evaluate 1536 paired cells.

For each allocation, certify one common legal policy over all models
consistent with the panel and all eight worlds. Nominal sensors are
parity functions. Protected sensors permit each probe's parity output
to be XORed with either no interaction or a single two-fact AND term.
This class includes both channels interacting simultaneously. The
protected audit separately flips either one channel on the states where
a pair of motor facts are both 1 (six single-channel shifts). These
shifts preserve all calibration labels. A false claim is a certified
task with any wrong or undefined action on a reserve state. For shifted
false claims take the union of failures over the six shifts. Compare
also to a no-calibration policy with the same flexible one-bit budget.

Primary hypothesis: nominal concentration yields at least 1/9 greater
macro coverage than nominal split with zero in-class false claims in
both arms. Protection hypothesis: protected concentration has zero
shifted false claims, nominal concentration has some, AND protected
concentration retains at least 1/18 more coverage than the no-data
reference. Falsifier: any failed conjunct rejects its hypothesis.
POSITIVE if both pass, MIXED if exactly one passes, NEGATIVE otherwise.
INVALID for missing or duplicate pairs, calibration count or multiset
mismatch, overlap with the five reserve worlds, nominal truth missing
from its fitted sets, or any shifted truth missing from the protected
sets. Keep the earlier studies and shift types separate.
"""


import argparse
from collections import Counter
from functools import cache
from hashlib import sha256
from itertools import combinations, permutations, product
import json
from pathlib import Path
from time import perf_counter, process_time

from experiments import exp291_motor_anchor_coverage as coverage
from experiments import exp292_motor_anchor_calibration as calibration
from experiments.exp291_motor_anchor_coverage import FACTS, MODES, TARGETS, WORLDS, answer, parity
from experiments.exp292_motor_anchor_calibration import RESERVE


def table(predicate) -> int:
    return sum(1 << world for world in WORLDS if predicate(world))


NOMINAL = tuple(table(lambda world: parity(world, mask)) for mask in WORLDS)
INTERACTIONS = tuple(table(lambda world: world & (a | b) == a | b) for a, b in combinations(FACTS, 2))
PROTECTED = tuple(sorted({base ^ effect for base in NOMINAL for effect in (0, *INTERACTIONS)}))
ARM_ORDER = ("concentrate", "split", "guard_concentrate", "guard_split", "no_data")


def designs() -> tuple:
    pairs = []
    for a, b, c in permutations(FACTS):
        concentrate = ((a, b, c), (a,))
        split = ((a, b), (a, c))
        pairs.extend(((concentrate, split), (concentrate[::-1], split[::-1])))
    return tuple(pairs)


DESIGNS = designs()


def bit(signal_table: int, world: int) -> int:
    return (signal_table >> world) & 1


def shifts(truth: tuple[int, int]) -> tuple[tuple[int, int], ...]:
    scan, wait = truth
    return tuple((scan ^ term, wait) for term in INTERACTIONS) + tuple((scan, wait ^ term) for term in INTERACTIONS)


def fit(truth: tuple[int, int], panel: tuple, sensors: tuple[int, ...]) -> tuple:
    compatible = []
    for signal, worlds in zip(truth, panel, strict=True):
        observed = sum(1 << state for state in worlds)
        compatible.append(tuple(candidate for candidate in sensors if (candidate ^ signal) & observed == 0))
    return tuple(compatible)


def decision_tree(
    support: int, positive: int, probes: tuple[int, int], mode: str, budget: int,
) -> tuple | None:
    yes = support & positive
    if yes == support or yes == 0:
        return ("answer", int(bool(yes)))
    if budget:
        remaining = budget - 1 if mode == "open" else 0
        for probe, high in enumerate(probes):
            ones, zeros = support & high, support & ~high
            if not ones or not zeros:
                continue
            low_tree = decision_tree(zeros, positive, probes, mode, remaining)
            high_tree = decision_tree(ones, positive, probes, mode, remaining)
            if low_tree is not None and high_tree is not None:
                return ("probe", probe, (low_tree, high_tree))
    return None


@cache
def plan(version: tuple, mode: str) -> tuple:
    models = tuple(product(*version))
    probes = tuple(sum(model[i] << (8 * index) for index, model in enumerate(models)) for i in range(2))
    repeat = sum(1 << (8 * index) for index in range(len(models)))
    full = 255 * repeat
    anchor_high = tuple(NOMINAL[fact] * repeat for fact in FACTS)
    decisions = []
    for target in TARGETS:
        positive = table(lambda world: answer(world, target)) * repeat
        for anchor, high in zip(FACTS, anchor_high, strict=True):
            low_tree = decision_tree(full ^ high, positive, probes, mode, 2)
            high_tree = decision_tree(high, positive, probes, mode, 2)
            if low_tree is not None and high_tree is not None:
                decisions.append((anchor, (low_tree, high_tree)))
                break
        else:
            decisions.append((0, None))
    return tuple(decisions)


def act(tree: tuple, anchor: int, truth: tuple[int, int], world: int) -> int:
    node = tree[parity(world, anchor)]
    while node[0] == "probe":
        _, probe, children = node
        node = children[bit(truth[probe], world)]
    return node[1]


def score(truth: tuple[int, int], policies: tuple) -> tuple[int, int, int]:
    masks = [0, 0, 0]
    altered = shifts(truth)
    for position, (anchor, tree) in enumerate(policies):
        if tree is None:
            continue
        task = TARGETS[position]
        flag = 1 << position
        masks[0] |= flag
        if any(act(tree, anchor, truth, world) != answer(world, task) for world in RESERVE):
            masks[1] |= flag
        if any(
            act(tree, anchor, variant, world) != answer(world, task)
            for variant in altered for world in RESERVE
        ):
            masks[2] |= flag
    return tuple(masks)


def cell(masks: tuple[int, int], design_index: int, mode: str) -> dict:
    truth = tuple(NOMINAL[mask] for mask in masks)
    concentrated, split = DESIGNS[design_index]
    variants = shifts(truth)
    arms = {}
    fitted_sizes = {}
    for panel_name, panel in (("concentrate", concentrated), ("split", split)):
        for arm, sensors in ((panel_name, NOMINAL), (f"guard_{panel_name}", PROTECTED)):
            version = fit(truth, panel, sensors)
            planned = plan(version, mode)
            arms[arm] = score(truth, planned)
            fitted_sizes[arm] = tuple(map(len, version))
            required = (truth,) if sensors is NOMINAL else (truth, *variants)
            if not all(left in version[0] and right in version[1] for left, right in required):
                raise ValueError("truth or covered shift missing after calibration")
    arms["no_data"] = score(truth, plan((PROTECTED, PROTECTED), mode))
    return {
        "masks": masks, "design": design_index, "mode": mode,
        "version_sizes": fitted_sizes, "arms": arms,
    }


def run(smoke: bool) -> dict:
    wall, cpu = perf_counter(), process_time()
    for concentrate, split in DESIGNS:
        if sum(map(len, concentrate)) != 4 or Counter(sum(concentrate, ())) != Counter(sum(split, ())):
            raise ValueError("unmatched four-observation panels")
        if set(sum(concentrate, ())) & set(RESERVE):
            raise ValueError("reserve overlap")
    truths = tuple(product(WORLDS, repeat=2))
    cases = (((1, 2), 0, "locked"), ((3, 4), 1, "open")) if smoke else product(truths, range(len(DESIGNS)), MODES)
    records = [cell(*case) for case in cases]
    return {
        "scope": "timing sample of frozen cells" if smoke else "Exp 293 complete paired suite",
        "worlds": WORLDS, "reserve": RESERVE, "targets": TARGETS, "arms": ARM_ORDER,
        "nominal_sensor_tables": NOMINAL, "interaction_tables": INTERACTIONS, "designs": DESIGNS,
        "arm_columns": ("certified_mask", "wrong_reserve_mask", "wrong_union_of_shifts_mask"),
        "cells": records,
        "source_sha256": {
            Path(path).name: sha256(Path(path).read_bytes()).hexdigest()
            for path in (__file__, coverage.__file__, calibration.__file__)
        },
        "wall_seconds": perf_counter() - wall, "cpu_seconds": process_time() - cpu,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    print(json.dumps(run(parser.parse_args().smoke), sort_keys=True))
