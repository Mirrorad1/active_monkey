"""Development-only checks for ranking equally informative motor anchors."""

from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from math import log2
from pathlib import Path
from time import perf_counter, process_time

from experiments import motor_anchor_pilot
from experiments.motor_anchor_pilot import World, expected_values


WORLD_BITS = tuple(product(range(2), repeat=2))
TASK_WEIGHTS = (Fraction(3, 4), Fraction(1, 4))
BUDGETS = range(3)


def worlds_for_task(visibility: tuple[bool, bool], task: int) -> tuple[World, ...]:
    observations = (0, int(visibility[0]), 0, 0, 0, int(visibility[1]))
    worlds = []
    for bits in WORLD_BITS:
        terminal = (2, 3) if bits[task] == 0 else (3, 2)
        active = (bits[0], 4 + bits[1], *terminal)
        moves = (active, active, (2, 2, 2, 2), (3, 3, 3, 3), active, active)
        worlds.append(World(moves, observations))
    return tuple(worlds)


def probe_history(world: World) -> tuple[int, int]:
    """Observe the fixed scan-then-wait policy, without accessing utility."""
    after_scan = world.moves[world.start][0]
    after_wait = world.moves[after_scan][1]
    return world.observations[after_scan], world.observations[after_wait]


def entropy(samples: tuple) -> float:
    probabilities = [count / len(samples) for count in Counter(samples).values()]
    return -sum(probability * log2(probability) for probability in probabilities)


def mean(values: tuple[Fraction, ...]) -> Fraction:
    return sum(values, Fraction()) / len(values)


def evaluate(visibility: tuple[bool, bool], budget: int) -> dict:
    by_task = tuple(worlds_for_task(visibility, task) for task in range(len(TASK_WEIGHTS)))
    # Probe behavior is identical across tasks. Anchor outcomes are actual
    # destination states, rather than labels drawn from the payoff table.
    worlds = by_task[0]
    histories = tuple(probe_history(world) for world in worlds)
    columns = tuple(tuple(world.moves[world.start][probe] for world in worlds) for probe in range(2))
    anchor_bits = tuple(entropy(column) for column in columns)
    predictive_bits = tuple(
        bits + entropy(histories) - entropy(tuple(zip(column, histories, strict=True)))
        for bits, column in zip(anchor_bits, columns, strict=True)
    )

    zero_value = full_value = oracle_value = Fraction()
    fixed_values = [Fraction(), Fraction()]
    for weight, task_worlds in zip(TASK_WEIGHTS, by_task, strict=True):
        zero, oracle = expected_values(task_worlds, budget, full_anchor=False)
        full, _ = expected_values(task_worlds, budget, full_anchor=True)
        zero_value += weight * zero
        oracle_value += weight * oracle
        full_value += weight * full
        for probe, column in enumerate(columns):
            for outcome, count in sorted(Counter(column).items()):
                members = tuple(
                    world for anchor, world in zip(column, task_worlds, strict=True)
                    if anchor == outcome
                )
                value, _ = expected_values(members, budget, full_anchor=False)
                fixed_values[probe] += weight * Fraction(count, len(column)) * value

    decision_choices = tuple(i for i, value in enumerate(fixed_values) if value == max(fixed_values))
    predictive_choices = tuple(i for i, value in enumerate(predictive_bits) if value == max(predictive_bits))
    return {
        "budget": budget,
        "anchor_bits": anchor_bits,
        "predictive_bits": predictive_bits,
        "decision_choices": decision_choices,
        "predictive_choices": predictive_choices,
        "decision_value": mean(tuple(fixed_values[i] for i in decision_choices)),
        "predictive_value": mean(tuple(fixed_values[i] for i in predictive_choices)),
        "fixed_values": tuple(fixed_values),
        "random_value": mean(tuple(fixed_values)),
        "zero_value": zero_value,
        "full_value": full_value,
        "oracle_value": oracle_value,
    }


def family_results(visibility: tuple[bool, bool]) -> tuple[dict, ...]:
    return tuple(evaluate(visibility, budget) for budget in BUDGETS)


def run() -> dict:
    wall, cpu = perf_counter(), process_time()
    families = {"scan_visible": (True, False), "wait_visible": (False, True), "both_visible": (True, True)}
    rows = {
        name: {"visibility": visibility, "results": family_results(visibility)}
        for name, visibility in families.items()
    }
    return {
        "scope": "constructed development cases excluded from confirmation",
        "world_bits": WORLD_BITS,
        "task_weights": TASK_WEIGHTS,
        "families": rows,
        "source_sha256": {
            Path(path).name: sha256(Path(path).read_bytes()).hexdigest()
            for path in (__file__, motor_anchor_pilot.__file__)
        },
        "timing": {"wall_seconds": perf_counter() - wall, "cpu_seconds": process_time() - cpu},
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True, default=str))
