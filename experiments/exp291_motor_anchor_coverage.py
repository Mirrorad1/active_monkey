"""Exp 291 predeclaration. When does one motor fact cover multiple tasks?

The world has three uniform binary motor facts, indexed by masks 1,2,4.
One anchor reveals one calibration-state motor transition and thus one of the
facts before the task is selected. Calibration transitions are unavailable
as probes. Include the zero-anchor reference.
Two probes emit parities of the facts, with masks 0..7. Enumerate all 36
unordered pairs with replacement, including constant probes (mask 0).
Budget is one or two. Locked mode repeats the first signal on any later
probe; open mode allows each probe to yield its own signal. The task is
known before probing. Give one utility for answering its Boolean target
correctly. Use seven nonconstant parity tasks, AND of all bits, and
majority of all bits. All eight worlds have equal positive weight.

Compare a constructive certificate (choose a common terminal answer in
each belief group, or split the group using a legal probe) against an
independent exact-value recursion over motor/sensor transition tables.
Report per-anchor coverage and the minimum number of facts in a menu
from which a task-informed selector could draw. A menu is impossible
if some task has no sufficient anchor. The main menu diagnostic uses
only coordinate tasks 1,2,4; full task results are also retained.
Separately compute a pooled reference that observes both probe signals,
even when the two signals cannot jointly be collected. For parity tasks,
audit elementary mask spans: anchor+one probe in locked or one-step
mode, and anchor+both probes in open two-step mode.

Hypothesis: coverage separates universal facts from task-dependent
menus even when a second probe is allowed under lock. POSITIVE requires
exact agreement between certificates and value=1 for every arm/task,
agreement with parity spans for every parity task, at least one locked
two-step family with a one-fact menu and one with minimum two facts,
and at least one pooled false positive at locked budget 2 but none at
open budget 2. Falsifier: any of these requirements fails. INVALID for
missing/duplicate cells, non-balanced anchor bits, nonunit world-known
oracles, or a value outside [0,1]. Synthesized finite enumeration only.
"""


import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from functools import reduce
from hashlib import sha256
from itertools import combinations, combinations_with_replacement, product
import json
from operator import or_
from pathlib import Path
from time import perf_counter, process_time

from experiments import motor_anchor_pilot
from experiments.motor_anchor_pilot import World, expected_values


FACTS = (1, 2, 4)
ANCHORS = (0, *FACTS)
WORLDS = tuple(range(8))
TARGETS = tuple(range(1, 10))
MODES = ("locked", "open")
BUDGETS = (1, 2)


def parity(world: int, mask: int) -> int:
    return (world & mask).bit_count() % 2


def answer(world: int, target: int) -> int:
    if target < 8:
        return parity(world, target)
    return int(world.bit_count() >= (3 if target == 8 else 2))


def world_for(bits: int, probes: tuple[int, int], mode: str, target: int) -> World:
    correct = (2, 3) if answer(bits, target) == 0 else (3, 2)
    open_moves = (4, 5)
    first, second = (4, 4), (5, 5)
    if mode == "open":
        first = second = open_moves
    calibration = tuple((9 + parity(bits, fact), 0, *correct) for fact in FACTS)
    return World(
        moves=(
            (*open_moves, *correct), (*open_moves, *correct), (2, 2, 2, 2), (3, 3, 3, 3),
            (*first, *correct), (*second, *correct), *calibration, (9, 9, 9, 9), (10, 10, 10, 10),
        ),
        observations=(0, 0, 0, 0, *(parity(bits, mask) for mask in probes), 0, 0, 0, 0, 0),
    )


def policy(worlds: tuple[int, ...], probes: tuple[int, int], target: int, mode: str, budget: int) -> tuple | None:
    answers = {answer(world, target) for world in worlds}
    if len(answers) == 1:
        return ("answer", answers.pop())
    if budget:
        remaining = budget - 1 if mode == "open" else 0
        for action, mask in enumerate(probes):
            groups = defaultdict(list)
            for world in worlds:
                groups[parity(world, mask)].append(world)
            children = {
                signal: policy(tuple(group), probes, target, mode, remaining)
                for signal, group in sorted(groups.items())
            }
            if all(child is not None for child in children.values()):
                return ("probe", action, children)
    return None


def in_span(target: int, masks: tuple[int, ...]) -> bool:
    span = {0}
    for mask in masks:
        span |= {value ^ mask for value in span}
    return target in span


def minimum_menu(coverage: tuple[int, int, int]) -> tuple[int, ...] | None:
    for size in range(1, len(FACTS) + 1):
        for menu in combinations(zip(FACTS, coverage, strict=True), size):
            if reduce(or_, (mask for _, mask in menu)) == 7:
                return tuple(fact for fact, _ in menu)
    return None


def cell(probes: tuple[int, int], mode: str, budget: int) -> dict:
    values = []
    certificate = []
    pooled = []
    spans = []
    counts = []
    oracle = []
    task_worlds = tuple(tuple(world_for(bits, probes, mode, task) for bits in WORLDS) for task in TARGETS)
    for i, anchor in enumerate(ANCHORS):
        calibration = tuple(0 if not anchor else world.moves[5 + i][0] - 9 for world in task_worlds[0])
        counts.append(sorted(Counter(calibration).values()))
        groups = tuple(tuple(bits for bits in WORLDS if calibration[bits] == bit) for bit in sorted(set(calibration)))
        cert_mask = pool_mask = span_mask = 0
        row = []
        for task, worlds in zip(TARGETS, task_worlds, strict=True):
            weight = 1 << (task - 1)
            value, world_known = Fraction(), Fraction()
            for group in groups:
                estimate, known = expected_values(tuple(worlds[bits] for bits in group), budget, full_anchor=False)
                value += len(group) * estimate
                world_known += len(group) * known
            if value.denominator != 1 or world_known.denominator != 1:
                raise ValueError("uniform deterministic coverage produced a non-integral world count")
            row.append(int(value))
            if anchor == 0:
                oracle.append(int(world_known))
            if all(policy(group, probes, task, mode, budget) is not None for group in groups):
                cert_mask |= weight
            # The pooled partition is intentionally given simultaneous access.
            pooled_keys = {
                (calibration[bits], *(parity(bits, mask) for mask in probes)): set()
                for bits in WORLDS
            }
            for bits in WORLDS:
                key = (calibration[bits], *(parity(bits, mask) for mask in probes))
                pooled_keys[key].add(answer(bits, task))
            if all(len(answers) == 1 for answers in pooled_keys.values()):
                pool_mask |= weight
            options = (probes,) if mode == "open" and budget == 2 else tuple((probe,) for probe in probes)
            if task < 8 and any(in_span(task, (anchor, *option)) for option in options):
                span_mask |= weight
        values.append(row)
        certificate.append(cert_mask)
        pooled.append(pool_mask)
        spans.append(span_mask)
    coordinate_coverage = tuple(
        sum(coordinate for coordinate in FACTS if mask & (1 << (coordinate - 1)))
        for mask in certificate[1:]
    )
    return {
        "probes": probes, "mode": mode, "budget": budget, "anchor_counts": counts,
        "success_worlds": values, "oracle_success_worlds": oracle,
        "certificate_masks": certificate, "pooled_masks": pooled, "span_masks": spans,
        "coordinate_coverage": coordinate_coverage, "menu": minimum_menu(coordinate_coverage),
    }


def run(smoke: bool) -> dict:
    wall, cpu = perf_counter(), process_time()
    cases = (
        (((2, 5), "locked", 2),)
        if smoke else product(combinations_with_replacement(range(8), 2), MODES, BUDGETS)
    )
    rows = [cell(*case) for case in cases]
    return {
        "scope": "timing probe of a frozen family" if smoke else "Exp 291 exhaustive finite suite",
        "world_count": len(WORLDS), "target_order": TARGETS, "anchor_order": ANCHORS,
        "cells": rows,
        "source_sha256": {
            Path(path).name: sha256(Path(path).read_bytes()).hexdigest()
            for path in (__file__, motor_anchor_pilot.__file__)
        },
        "wall_seconds": perf_counter() - wall, "cpu_seconds": process_time() - cpu,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    print(json.dumps(run(parser.parse_args().smoke), sort_keys=True))
