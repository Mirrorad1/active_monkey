from collections import Counter

from experiments.exp293_motor_anchor_allocation import (
    NOMINAL,
    PROTECTED,
    designs,
    fit,
    plan,
    score,
    shifts,
)


def test_paired_designs_balance_observations_worlds_and_channel_roles():
    pairs = designs()
    assert len(pairs) == 12
    for concentrate, split in pairs:
        assert sum(map(len, concentrate)) == sum(map(len, split)) == 4
        assert Counter(sum(concentrate, ())) == Counter(sum(split, ()))
        assert tuple(sorted(map(len, concentrate))) == (1, 3)
        assert tuple(map(len, split)) == (2, 2)


def test_cross_talk_is_undetected_at_basis_but_represented_by_guard():
    truth = (NOMINAL[1], NOMINAL[2])
    panel, _ = designs()[0]
    nominal = fit(truth, panel, NOMINAL)
    protected = fit(truth, panel, PROTECTED)
    assert tuple(map(len, nominal)) == (1, 4)
    assert tuple(map(len, protected)) == (4, 16)
    assert all(left in protected[0] and right in protected[1] for left, right in shifts(truth))
    assert any(left not in nominal[0] for left, _ in shifts(truth))


def test_nominal_plan_can_fail_on_the_cross_talk_it_did_not_model():
    truth = (NOMINAL[1], NOMINAL[2])
    panel, _ = designs()[0]
    claims, clean_errors, shift_errors = score(truth, plan(fit(truth, panel, NOMINAL), "locked"))
    assert claims.bit_count() == 5
    assert clean_errors == 0
    assert shift_errors != 0
    _, _, guarded_errors = score(truth, plan(fit(truth, panel, PROTECTED), "locked"))
    assert guarded_errors == 0


def test_every_basis_only_version_keeps_a_free_observation_world_per_anchor_branch():
    from experiments.exp293_motor_anchor_allocation import bit

    for left in NOMINAL:
        for right in NOMINAL:
            for paired in designs():
                for panel in paired:
                    scan, wait = fit((left, right), panel, PROTECTED)
                    for anchor in (1, 2, 4):
                        for label in (0, 1):
                            assert any(
                                bool(world & anchor) == label
                                and {bit(sensor, world) for sensor in scan} == {0, 1}
                                and {bit(sensor, world) for sensor in wait} == {0, 1}
                                for world in (3, 5, 6, 7)
                            )
