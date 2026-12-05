from fractions import Fraction

import pytest

from experiments.motor_anchor_development import evaluate, family_results


def test_one_bit_anchors_can_rank_oppositely_for_prediction_and_decisions():
    result = evaluate((True, False), 1)
    assert result["anchor_bits"] == (1, 1)
    assert result["predictive_bits"] == (1, 0)
    assert result["decision_choices"] == (1,)
    assert result["predictive_choices"] == (0,)
    assert result["decision_value"] == 1
    assert result["predictive_value"] == Fraction(7, 8)
    assert result["random_value"] == Fraction(15, 16)


def test_task_frequency_controls_zero_probe_choice():
    result = evaluate((True, False), 0)
    assert result["decision_choices"] == (0,)
    assert result["fixed_values"] == (Fraction(7, 8), Fraction(5, 8))
    assert result["zero_value"] == Fraction(1, 2)
    assert result["full_value"] == result["oracle_value"] == 1


def test_visibility_switch_reverses_predictive_preference():
    result = evaluate((False, True), 1)
    assert result["predictive_choices"] == (1,)
    assert result["decision_choices"] == (0,)
    assert result["predictive_value"] == Fraction(5, 8)


def test_both_visible_allows_an_unanchored_agent_to_tie():
    result = evaluate((True, True), 1)
    assert result["predictive_choices"] == result["decision_choices"] == (0, 1)
    assert result["zero_value"] == result["random_value"] == 1


@pytest.mark.parametrize("visibility", [(True, False), (False, True), (True, True)])
def test_more_probes_cannot_lower_value(visibility):
    results = family_results(visibility)
    for metric in ("zero_value", "decision_value", "predictive_value"):
        assert [row[metric] for row in results] == sorted(row[metric] for row in results)
