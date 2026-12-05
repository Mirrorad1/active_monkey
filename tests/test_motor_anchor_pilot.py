from dataclasses import replace
from fractions import Fraction

import pytest

from experiments.motor_anchor_pilot import World, audit_pair, fixture_cases, regret


@pytest.mark.parametrize("budget", range(4))
def test_equal_decisions_do_not_require_world_identification(budget):
    worlds = fixture_cases()["same_decision"]
    assert regret(worlds, budget, full_anchor=False) == 0
    assert audit_pair(*worlds).distinguishing_sequence == ("scan",)


def test_a_legal_probe_resolves_decision_relevant_uncertainty():
    worlds = fixture_cases()["learnable"]
    assert regret(worlds, 0, full_anchor=False) == Fraction(1, 2)
    assert regret(worlds, 1, full_anchor=False) == 0
    assert regret(worlds, 0, full_anchor=True) == 0
    assert audit_pair(*worlds).distinguishing_sequence == ("scan",)


@pytest.mark.parametrize("budget", range(4))
def test_unobservable_motor_difference_preserves_a_regret_floor(budget):
    worlds = fixture_cases()["equivalent"]
    assert regret(worlds, budget, full_anchor=False) == Fraction(1, 2)
    assert regret(worlds, budget, full_anchor=True) == 0
    audit = audit_pair(*worlds)
    assert audit.distinguishing_sequence is None
    assert audit.reachable_pairs == ((0, 0), (1, 0))


def test_full_motor_anchor_groups_worlds_with_the_same_motor_table():
    first, second = fixture_cases()["learnable"]
    # The same motor table starts in opposite latent states. With no probes,
    # neither start state emits a signal to the learner.
    moves = ((1, 0, 2, 3), (0, 1, 3, 2), (2, 2, 2, 2), (3, 3, 3, 3))
    worlds = (replace(first, moves=moves), replace(second, moves=moves, start=1))
    assert regret(worlds, 0, full_anchor=True) == Fraction(1, 2)


def test_unbounded_equivalence_check_finds_a_late_witness():
    moves = ((1, 0, 2, 3), (2, 1, 2, 3), (2, 2, 2, 3), (3, 3, 3, 3))
    left = World(moves=moves, observations=(0, 0, 0, 0))
    right = World(moves=moves, observations=(0, 0, 1, 0))
    assert audit_pair(left, right).distinguishing_sequence == ("scan", "scan")


def test_known_world_oracle_has_same_budget_to_reach_the_goal():
    moves = ((1, 0, 3, 3), (1, 1, 2, 3), (2, 2, 2, 2), (3, 3, 3, 3))
    worlds = (World(moves=moves, observations=(0, 0, 0, 0)),)
    assert regret(worlds, 0, full_anchor=False) == 0
    assert regret(worlds, 1, full_anchor=False) == 0
