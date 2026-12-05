from experiments.exp294_motor_anchor_joint_calibration import (
    FACTS, NOMINAL, RESERVE, SENSORS, TERMS, fit, panels, policy, score, sensor,
)


def test_three_center_triples_separate_all_interaction_hypotheses():
    for basis, detection, separating, early in panels():
        assert all(len(panel) == 7 for panel in (basis, detection, separating))
        assert len(early) == 6
        assert not set(basis + detection + separating) & set(RESERVE)
        assert len({fit(truth, separating) for truth in SENSORS}) == len(SENSORS)
        assert any(len(fit(truth, detection)) > 1 for truth in SENSORS)


def test_a_policy_for_an_inexact_version_must_handle_both_models():
    sensors = (sensor(FACTS[0], 0), sensor(FACTS[0], TERMS[-1]))
    assert policy(sensors, 3) is None
    # Coordinate tasks always admit a policy even with the entire model class.
    assert score(NOMINAL[0], (policy(SENSORS, 1),), (1,)) == (1, 0)


def test_repeating_basis_states_leaves_all_seven_interactions():
    truth = sensor(7, TERMS[-1])
    baseline, _, _, _ = panels()[0]
    assert len(fit(truth, baseline)) == 7


def test_dense_detection_alone_preserves_known_sensor_coverage():
    from experiments.exp294_motor_anchor_joint_calibration import TARGETS

    for truth in SENSORS:
        detected = fit(truth, FACTS + (15,))
        for task in TARGETS:
            assert (policy(detected, task) is not None) == (policy((truth,), task) is not None)
