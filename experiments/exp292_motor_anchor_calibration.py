"""Exp 292 predeclaration. Motor-anchor certificates from partial calibration.

True models are all 64 ordered pairs of parity probe masks on three binary
facts (0 through 7 per probe). Evaluate the nine tasks and both probe modes
from Exp 291 with a two-probe budget. Use one-bit anchors 1,2,4. The anchor
supplier knows the task but neither the true model nor the deployment world.

Three panels of labelled calibration states, listed per probe, are
((1,2,4),(1,2)), ((2,4),(1,2,4)), and ((1,4),(1,4)). Calibration is
offline, with a separate reset for each observation. Reserve all five
worlds other than 1,2,4 for deployment. Keep all probe models consistent
with the panel and all eight world states in version-space planning.
Deploy the exact policy tree that achieved the guarantee. Missing
branches count as failures. Tie-break by ascending anchor and probe.

Compare flexible certificate (first successful anchor) to each fixed
anchor with identical calibration and robust planning, no-data flexible
certificate over all 64 models, and a flexible plug-in policy built from
the lexicographically first consistent model. Coverage means fraction of
tasks certified. A false claim is an asserted guarantee with at least
one wrong or undefined reserve-world action.

Hypothesis: version-space certification improves coverage while keeping
reserve-world guarantees in the modeled class. POSITIVE requires zero
version-space false claims, coverage advantage at least 1/9 over no data
AND at least 1/18 over the strongest fixed anchor on all 384 primary
cells (64 models x 3 panels x 2 modes), and at least one plug-in false
claim. Falsifier: any conjunct fails. Instrument INVALID if a cell is
missing or duplicated, anchors are not balanced on the eight-state
prior, true model is not in its version space, or the deployment bank
overlaps the calibration bank. Log coverage and false claims jointly.

Separately repeat reserve execution with scan flipped only at state 7,
which was not calibrated. This deliberately off-model audit is
descriptive and never changes the primary verdict.
"""


import argparse
from collections import defaultdict
from functools import cache
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from time import perf_counter, process_time

from experiments import exp291_motor_anchor_coverage as coverage
from experiments.exp291_motor_anchor_coverage import FACTS, MODES, TARGETS, WORLDS, answer, parity


MODELS = tuple(product(range(8), repeat=2))
PANELS = (((1, 2, 4), (1, 2)), ((2, 4), (1, 2, 4)), ((1, 4), (1, 4)))
RESERVE = (0, 3, 5, 6, 7)
ARM_ORDER = ("flex", "fixed_1", "fixed_2", "fixed_4", "no_data", "plug_in")


def fit(truth: tuple[int, int], panel: tuple[tuple[int, ...], ...]) -> tuple[tuple[int, int], ...]:
    eligible = []
    for probe, examples in enumerate(panel):
        signals = tuple(parity(bits, truth[probe]) for bits in examples)
        eligible.append(
            tuple(
                mask for mask in range(8)
                if tuple(parity(bits, mask) for bits in examples) == signals
            )
        )
    return tuple(product(*eligible))


def solve(states: tuple, target: int, mode: str, remaining: int) -> tuple | None:
    answers = {answer(bits, target) for _, bits in states}
    if len(answers) == 1:
        return ("answer", answers.pop())
    if remaining:
        child_budget = remaining - 1 if mode == "open" else 0
        for probe in range(2):
            branches = defaultdict(list)
            for model, bits in states:
                branches[parity(bits, model[probe])].append((model, bits))
            children = {
                signal: solve(tuple(group), target, mode, child_budget)
                for signal, group in branches.items()
            }
            if all(child is not None for child in children.values()):
                return ("probe", probe, children)
    return None


@cache
def policy_for(models: tuple[tuple[int, int], ...], target: int, anchor: int, mode: str) -> tuple | None:
    if not models:
        raise ValueError("version space is empty")
    trees = tuple(
        solve(
            tuple((model, bits) for model in models for bits in WORLDS if parity(bits, anchor) == bit),
            target, mode, 2,
        )
        for bit in (0, 1)
    )
    if all(tree is not None for tree in trees):
        return trees
    return None


def act(
    policy: tuple, anchor: int, truth: tuple[int, int], world: int, *, shift: bool = False,
) -> int | None:
    node = policy[parity(world, anchor)]
    while node is not None:
        if node[0] == "answer":
            return node[1]
        _, probe, children = node
        signal = parity(world, truth[probe]) ^ int(shift and probe == 0 and world == 7)
        node = children.get(signal)
    return None


def flexible(models: tuple, target: int, mode: str) -> tuple[int, tuple | None]:
    for anchor in FACTS:
        tree = policy_for(models, target, anchor, mode)
        if tree is not None:
            return anchor, tree
    return 0, None


def score(truth: tuple[int, int], policies: tuple[tuple[int, tuple | None], ...]) -> tuple[int, int, int]:
    certified = wrong = shifted_wrong = 0
    for target, (anchor, tree) in zip(TARGETS, policies, strict=True):
        if tree is None:
            continue
        flag = 1 << (target - 1)
        certified |= flag
        if any(act(tree, anchor, truth, world) != answer(world, target) for world in RESERVE):
            wrong |= flag
        if any(act(tree, anchor, truth, world, shift=True) != answer(world, target) for world in RESERVE):
            shifted_wrong |= flag
    return certified, wrong, shifted_wrong


def cell(truth: tuple[int, int], panel_index: int, mode: str) -> dict:
    panel = PANELS[panel_index]
    models = fit(truth, panel)
    arms = {}
    for arm, candidates in (("flex", models), ("no_data", MODELS), ("plug_in", models[:1])):
        arms[arm] = score(truth, tuple(flexible(candidates, target, mode) for target in TARGETS))
    for anchor in FACTS:
        arms[f"fixed_{anchor}"] = score(
            truth, tuple((anchor, policy_for(models, target, anchor, mode)) for target in TARGETS)
        )
    return {
        "truth": truth, "panel": panel_index, "mode": mode,
        "version_mask": hex(sum(1 << (8 * left + right) for left, right in models)),
        "reserve_mask": sum(1 << world for world in RESERVE),
        "arms": arms,
    }


def run(smoke: bool) -> dict:
    wall, cpu = perf_counter(), process_time()
    cases = (
        (((4, 2), 0, "open"), ((3, 5), 2, "locked"))
        if smoke else product(MODELS, range(len(PANELS)), MODES)
    )
    records = [cell(*case) for case in cases]
    return {
        "scope": "timing sample of frozen cells" if smoke else "Exp 292 complete finite suite",
        "worlds": WORLDS, "panels": PANELS, "targets": TARGETS, "arms": ARM_ORDER,
        "anchor_counts": {fact: [sum(parity(bits, fact) == bit for bits in WORLDS) for bit in (0, 1)] for fact in FACTS},
        "arm_columns": ("certified_mask", "wrong_reserve_mask", "wrong_shifted_reserve_mask"),
        "cells": records,
        "source_sha256": {
            Path(path).name: sha256(Path(path).read_bytes()).hexdigest()
            for path in (__file__, coverage.__file__)
        },
        "wall_seconds": perf_counter() - wall, "cpu_seconds": process_time() - cpu,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    print(json.dumps(run(parser.parse_args().smoke), sort_keys=True))
