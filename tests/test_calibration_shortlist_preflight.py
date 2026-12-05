from fractions import Fraction

from active_loop.calibration_risk import first_feasible_sample


def test_preflight_uses_projected_errors_and_library_multiplicity():
    shortlist = first_feasible_sample(538, 269, 430, Fraction(1, 8), Fraction(1, 5), 2)
    assert shortlist == (269, 34, 51)
    full = first_feasible_sample(538, 269, 269, Fraction(1, 8), Fraction(1, 5), 23)
    assert full is None


def test_small_populations_can_fail_before_outcomes_are_scored():
    assert first_feasible_sample(82, 41, 65, Fraction(1, 8), Fraction(1, 5), 2) is None
