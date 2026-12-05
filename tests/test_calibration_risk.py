from fractions import Fraction
from math import comb

from active_loop.calibration_risk import remaining_error_upper, select_policy


def test_remaining_bound_uses_hypergeometric_tail_and_subtracts_seen_errors():
    assert remaining_error_upper(10, 5, 0, Fraction(1, 20)) == 3
    assert remaining_error_upper(10, 5, 5, Fraction(1, 20)) == 5
    assert remaining_error_upper(10, 10, 2, Fraction(1, 20)) == 0


def test_exact_upper_bound_coverage_across_small_finite_population():
    population, sampled, alpha = 10, 5, Fraction(1, 20)
    for failures in range(population + 1):
        uncovered = sum(
            comb(failures, seen) * comb(population - failures, sampled - seen)
            for seen in range(max(0, sampled - population + failures), min(sampled, failures) + 1)
            if failures - seen > remaining_error_upper(population, sampled, seen, alpha)
        )
        assert Fraction(uncovered, comb(population, sampled)) <= alpha


def test_selection_uses_familywise_bound_and_can_abstain():
    scores = [(100, 1), (60, 0)]
    assert select_policy(scores, 10, 5, Fraction(1, 5), bounded=False) == 0
    assert select_policy(scores, 10, 5, Fraction(1, 5), bounded=True) is None
    assert select_policy([(30, 0), (60, 0)], 100, 90, Fraction(1, 5), bounded=True) == 1


def test_zero_error_preflight_detects_an_infeasible_risk_design():
    alpha = Fraction(1, 460)
    assert Fraction(remaining_error_upper(64, 48, 0, alpha), 16) == Fraction(1, 4)
    # Feasibility is discrete and sampling another table may shrink the
    # denominator faster than the upper bound drops.
    assert Fraction(remaining_error_upper(64, 49, 0, alpha), 15) == Fraction(1, 5)
    assert Fraction(remaining_error_upper(64, 50, 0, alpha), 14) > Fraction(1, 5)
