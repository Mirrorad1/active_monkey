"""Exp 290. Can a cheap decision-aware anchor rule transfer beyond the pilot?

Each of four new observation structures defines probe emissions in order
(scan first, wait first, wait after scan, scan after wait):
delayed=(a,0,b,a), parity=(a^b,0,b,a^b), gated=(a,a*b,b,a),
redundant=(a,a,a^b,a). Repeat probes leave the state and signal unchanged.
The two anchors reveal the actual destination of scan or wait from start,
respectively determined by balanced binary motor facts a and b. Priors over
00,01,10,11 are 2:2:2:2, 3:1:1:3, 1:3:3:1. Terminal utility is one for
correctly answering the task's Boolean target, zero otherwise. Targets are
a,b,a XOR b,a AND b. Task weights are 4:1:2:1, 1:4:1:2, 2:2:2:2.
Choose the anchor before the sampled task and world. Controllers see the
task before probing. Probe budgets are one and two. Oracle knows the world
and has the same budget. Enumerate all prior tickets exactly.

Fixed rule: score each anchor by Boolean influence (uniform truth-table
bit-flip frequency, averaged over tasks) times remaining anchor entropy
after probing. Remaining entropy is averaged over uniform fixed action
sequences at the budget, conditioning on each sequence's observation
history. No fitting or downstream value enters the rank. Equal-score
choices are uniform (absolute tolerance 1e-12).

Baselines: task-only influence, residual entropy alone, predictive information
(one bit minus residual entropy), fixed scan, fixed wait, uniform random.
Zero/full motor anchors are references. Controllers are exact for all arms.

Predeclared POSITIVE requires mean candidate success minus EACH of the six
baseline success rates >= 1/32 across all 72 equally weighted cells AND
strictly larger mean success than predictive information in at least 3 of
the 4 structures. Falsifier: otherwise NEGATIVE. Differences in success equal reductions
in regret because the oracle is common. Instrument INVALID if cell coverage
is incomplete, an anchor fails to be a balanced one-bit motor fact, an arm or
oracle leaves [0,1], any arm exceeds the oracle or falls below zero anchor,
or the full anchor/known-world reference differs from 1. Constructed pilot
and unit tests are excluded. Outcomes describe this finite suite only.
"""


import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from time import perf_counter, process_time

from experiments import motor_anchor_development, motor_anchor_pilot
from experiments.motor_anchor_development import entropy, mean
from experiments.motor_anchor_pilot import World, expected_values


BITS = tuple(product(range(2), repeat=2))
STRUCTURES = ("delayed", "parity", "gated", "redundant")
PRIORS = ((2, 2, 2, 2), (3, 1, 1, 3), (1, 3, 3, 1))
MIXES = ((4, 1, 2, 1), (1, 4, 1, 2), (2, 2, 2, 2))
BUDGETS = (1, 2)
BASELINES = ("task_only", "residual", "predictive", "fixed_scan", "fixed_wait", "random")


def targets(bits: tuple[int, int]) -> tuple[int, int, int, int]:
    a, b = bits
    return a, b, a ^ b, a & b


def world_for(structure: str, bits: tuple[int, int], task: int) -> World:
    a, b = bits
    scan, wait = 4 + a, 6 + b
    first_scan, first_wait, second_wait, second_scan = {
        "delayed": (a, 0, b, a),
        "parity": (a ^ b, 0, b, a ^ b),
        "gated": (a, a * b, b, a),
        "redundant": (a, a, a ^ b, a),
    }[structure]
    terminal = (2, 3) if targets(bits)[task] == 0 else (3, 2)
    moves = (
        (scan, wait, *terminal),
        (scan, wait, *terminal),
        (2, 2, 2, 2),
        (3, 3, 3, 3),
        (4, 8, *terminal),
        (5, 8, *terminal),
        (9, 6, *terminal),
        (9, 7, *terminal),
        (8, 8, *terminal),
        (9, 9, *terminal),
    )
    return World(moves, (0, 0, 0, 0, first_scan, first_scan, first_wait, first_wait, second_wait, second_scan))


def history(world: World, probes: tuple[int, ...]) -> tuple[int, ...]:
    state = world.start
    observations = []
    for probe in probes:
        state = world.moves[state][probe]
        observations.append(world.observations[state])
    return tuple(observations)


def influence(mix: tuple[int, ...], probe: int) -> Fraction:
    flips = (2, 1)[probe]
    changes = sum(
        weight
        for i, bits in enumerate(BITS)
        for task, weight in enumerate(mix)
        if targets(bits)[task] != targets(BITS[i ^ flips])[task]
    )
    return Fraction(changes, len(BITS) * sum(mix))


def best_choices(scores: tuple[float, float]) -> tuple[int, ...]:
    return tuple(i for i, score in enumerate(scores) if max(scores) - score <= 1e-12)


def cell_values(structure: str, prior: tuple[int, ...], mix: tuple[int, ...], budget: int) -> dict:
    tickets = tuple(bits for bits, count in zip(BITS, prior, strict=True) for _ in range(count))
    worlds = tuple(world_for(structure, bits, 0) for bits in tickets)
    columns = tuple(tuple(world.moves[0][probe] for world in worlds) for probe in range(2))
    bits = tuple(entropy(column) for column in columns)
    histories = tuple(
        tuple(history(world, probes) for world in worlds)
        for probes in product(range(2), repeat=budget)
    )
    hist_entropy = tuple(entropy(row) for row in histories)
    residual = tuple(
        sum(entropy(tuple(zip(column, row, strict=True))) - h for row, h in zip(histories, hist_entropy, strict=True))
        / len(histories)
        for column in columns
    )
    relevance = tuple(influence(mix, probe) for probe in range(2))
    selectors = {
        "candidate": best_choices(tuple(r * u for r, u in zip(relevance, residual, strict=True))),
        "task_only": best_choices(relevance),
        "residual": best_choices(residual),
        "predictive": best_choices(tuple(b - u for b, u in zip(bits, residual, strict=True))),
        "fixed_scan": (0,),
        "fixed_wait": (1,),
        "random": (0, 1),
    }

    values = dict.fromkeys(("zero", "full", "oracle"), Fraction())
    fixed = [Fraction(), Fraction()]
    for task, task_count in enumerate(mix):
        weight = Fraction(task_count, sum(mix))
        task_worlds = tuple(world_for(structure, bits, task) for bits in tickets)
        zero, oracle = expected_values(task_worlds, budget, full_anchor=False)
        full, _ = expected_values(task_worlds, budget, full_anchor=True)
        for metric, value in (("zero", zero), ("full", full), ("oracle", oracle)):
            values[metric] += weight * value
        for probe, column in enumerate(columns):
            for outcome, count in Counter(column).items():
                members = tuple(
                    world for anchor, world in zip(column, task_worlds, strict=True)
                    if anchor == outcome
                )
                value, _ = expected_values(members, budget, full_anchor=False)
                fixed[probe] += weight * Fraction(count, len(column)) * value
    values.update(
        (arm, mean(tuple(fixed[i] for i in choices))) for arm, choices in selectors.items()
    )
    return {
        "structure": structure, "prior": prior, "mix": mix, "budget": budget,
        "bits": bits, "anchor_counts": [sorted(Counter(column).values()) for column in columns],
        "relevance": relevance, "residual_bits": residual, "selectors": selectors, "values": values,
    }


def run(smoke: bool) -> dict:
    wall, cpu = perf_counter(), process_time()
    designs = (
        (("gated", (5, 3, 3, 5), (1, 2, 3, 4), 2),)
        if smoke else tuple(product(STRUCTURES, PRIORS, MIXES, BUDGETS))
    )
    cells = [cell_values(*design) for design in designs]
    return {
        "scope": "excluded timing smoke" if smoke else "Exp 290 frozen confirmation",
        "cells": cells,
        "source_sha256": {
            Path(path).name: sha256(Path(path).read_bytes()).hexdigest()
            for path in (__file__, motor_anchor_development.__file__, motor_anchor_pilot.__file__)
        },
        "wall_seconds": perf_counter() - wall,
        "cpu_seconds": process_time() - cpu,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    print(json.dumps(run(parser.parse_args().smoke), sort_keys=True, default=str))
