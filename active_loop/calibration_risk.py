"""Finite-population error bounds for a frozen collection of policies."""

from fractions import Fraction
from math import ceil, comb


def remaining_error_upper(population: int, sampled: int, seen: int, alpha: Fraction) -> int:
    """Invert the one-sided hypergeometric tail for errors in unsampled units."""
    if not 0 <= seen <= sampled <= population or not 0 < alpha < 1:
        raise ValueError("invalid population, sample, error count, or tail probability")
    denominator = comb(population, sampled)
    low, high = seen, seen + population - sampled
    while low < high:
        failures = (low + high + 1) // 2
        floor = max(0, sampled - (population - failures))
        numerator = sum(
            comb(failures, successes) * comb(population - failures, sampled - successes)
            for successes in range(floor, min(seen, failures) + 1)
        )
        if numerator * alpha.denominator > denominator * alpha.numerator:
            low = failures
        else:
            high = failures - 1
    return low - seen


def select_policy(
    scores: list[tuple[int, int]], population: int, sampled: int, cap: Fraction, *, bounded: bool,
) -> int | None:
    """Choose by correct answers, failure count, then stable policy index.

    Scores contain correct-answer totals and the number of failed sampled
    units. Bounded selection uses a familywise 95% confidence level for a
    single random split among the frozen policies. None means abstain.
    """
    if not 0 < sampled < population or not 0 <= cap <= 1:
        raise ValueError("selection requires a nonempty sample and complement and a valid cap")
    if any(correct < 0 or not 0 <= errors <= sampled for correct, errors in scores):
        raise ValueError("invalid tuning score")
    alpha = Fraction(1, 20 * len(scores)) if scores else Fraction(1, 20)
    qualified = []
    for index, (correct, errors) in enumerate(scores):
        risk = (
            Fraction(remaining_error_upper(population, sampled, errors, alpha), population - sampled)
            if bounded else Fraction(errors, sampled)
        )
        if risk <= cap:
            qualified.append((correct, -errors, -index))
    return -max(qualified)[2] if qualified else None


def first_feasible_sample(
    population: int,
    minimum: int,
    maximum: int,
    projected_rate: Fraction,
    cap: Fraction,
    candidates: int,
) -> tuple[int, int, int] | None:
    """Return sample size, projected failures, and upper remaining failures."""
    if (
        not 0 < minimum <= maximum < population or not 0 <= projected_rate <= 1
        or not 0 <= cap <= 1 or candidates < 1
    ):
        raise ValueError("invalid risk preflight parameters")
    alpha = Fraction(1, 20 * candidates)
    for sampled in range(minimum, maximum + 1):
        projected = ceil(sampled * projected_rate)
        upper = remaining_error_upper(population, sampled, projected, alpha)
        if Fraction(upper, population - sampled) <= cap:
            return sampled, projected, upper
    return None
