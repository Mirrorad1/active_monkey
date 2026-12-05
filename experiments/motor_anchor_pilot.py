"""Excluded feasibility pilot for the motor-anchor benchmark.

The prior is uniform. The start emits no observation. Scan and wait can be
used before the final left or right decision. Probes emit the destination
state's observation. A terminal decision ends the episode and its utility
is scored offline. The full motor anchor reveals the transition table only.
"""

from collections import defaultdict, deque
from dataclasses import asdict, dataclass
from fractions import Fraction
from functools import cache
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter, process_time


PROBES = ("scan", "wait")
DECISIONS = ("left", "right")
GOAL = 2
BUDGETS = range(4)


@dataclass(frozen=True)
class World:
    moves: tuple[tuple[int, int, int, int], ...]
    observations: tuple[int, ...]
    start: int = 0


@dataclass(frozen=True)
class PairAudit:
    distinguishing_sequence: tuple[str, ...] | None
    reachable_pairs: tuple[tuple[int, int], ...]


def audit_pair(left: World, right: World) -> PairAudit:
    """Find a shortest probe witness or exhaust the reachable product states."""
    start = (left.start, right.start)
    paths = {start: ()}
    pending = deque([start])
    while pending:
        pair = pending.popleft()
        for probe, name in enumerate(PROBES):
            next_left = left.moves[pair[0]][probe]
            next_right = right.moves[pair[1]][probe]
            path = paths[pair] + (name,)
            if left.observations[next_left] != right.observations[next_right]:
                return PairAudit(path, tuple(sorted(paths)))
            next_pair = (next_left, next_right)
            if next_pair not in paths:
                paths[next_pair] = path
                pending.append(next_pair)
    return PairAudit(None, tuple(sorted(paths)))


def expected_values(
    worlds: tuple[World, ...], budget: int, *, full_anchor: bool
) -> tuple[Fraction, Fraction]:
    """Return the learner and known-world oracle values with a common horizon."""
    if not worlds or budget < 0:
        raise ValueError("expected a nonempty world set and nonnegative probe budget")

    @cache
    def best(belief: tuple[tuple[int, int], ...], remaining: int) -> int:
        # Count successful hypotheses. Uniform weights and deterministic
        # observations make this an integer at every reachable belief.
        stop = max(
            sum(worlds[index].moves[state][action] == GOAL for index, state in belief)
            for action in range(len(PROBES), len(PROBES) + len(DECISIONS))
        )
        if not remaining or stop == len(belief):
            return stop

        values = [stop]
        for probe in range(len(PROBES)):
            observations = defaultdict(list)
            for index, state in belief:
                world = worlds[index]
                next_state = world.moves[state][probe]
                observations[world.observations[next_state]].append((index, next_state))
            values.append(
                sum(best(tuple(group), remaining - 1) for group in observations.values())
            )
        return max(values)

    initial = tuple((index, world.start) for index, world in enumerate(worlds))
    groups = defaultdict(list)
    for index, state in initial:
        anchor = worlds[index].moves if full_anchor else None
        groups[anchor].append((index, state))

    learner = sum(best(tuple(group), budget) for group in groups.values())
    oracle = sum(best((hypothesis,), budget) for hypothesis in initial)
    return Fraction(learner, len(worlds)), Fraction(oracle, len(worlds))


def regret(worlds: tuple[World, ...], budget: int, *, full_anchor: bool) -> Fraction:
    learner, oracle = expected_values(worlds, budget, full_anchor=full_anchor)
    return oracle - learner


def fixture_cases() -> dict[str, tuple[World, World]]:
    terminal = ((2, 2, 2, 2), (3, 3, 3, 3))
    scan_toggles = World(
        moves=((1, 0, 2, 3), (0, 1, 2, 3)) + terminal,
        observations=(0, 1, 0, 0),
    )
    scan_stays = World(
        moves=((0, 0, 3, 2), (1, 1, 3, 2)) + terminal,
        observations=(0, 1, 0, 0),
    )
    same_goal = World(
        moves=((0, 0, 2, 3), (1, 1, 2, 3)) + terminal,
        observations=scan_stays.observations,
    )
    silent_toggle = World(moves=scan_toggles.moves, observations=(0, 0, 0, 0))
    return {
        "same_decision": (scan_toggles, same_goal),
        "learnable": (scan_toggles, scan_stays),
        "equivalent": (silent_toggle, scan_stays),
    }


def run() -> dict:
    started_wall, started_cpu = perf_counter(), process_time()
    cases = {}
    for name, worlds in fixture_cases().items():
        rows = []
        for budget in BUDGETS:
            zero, oracle = expected_values(worlds, budget, full_anchor=False)
            full, _ = expected_values(worlds, budget, full_anchor=True)
            rows.append(
                {
                    "budget": budget,
                    "oracle_value": str(oracle),
                    "zero_anchor_value": str(zero),
                    "full_anchor_value": str(full),
                    "zero_anchor_regret": str(oracle - zero),
                    "full_anchor_regret": str(oracle - full),
                }
            )
        cases[name] = {
            "worlds": [asdict(world) for world in worlds],
            "pair_audit": asdict(audit_pair(*worlds)),
            "rows": rows,
        }
    return {
        "scope": "excluded deterministic feasibility fixture",
        "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "protocol": {
            "probe_actions": PROBES,
            "terminal_actions": DECISIONS,
            "goal_state": GOAL,
            "prior": "uniform",
            "start_observed": False,
            "terminal_scoring": "offline",
        },
        "cases": cases,
        "timing": {
            "wall_seconds": perf_counter() - started_wall,
            "cpu_seconds": process_time() - started_cpu,
        },
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
