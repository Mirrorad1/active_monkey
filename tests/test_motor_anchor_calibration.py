from experiments.exp292_motor_anchor_calibration import (
    PANELS,
    act,
    cell,
    fit,
    policy_for,
)


def test_fit_retains_alias_not_seen_by_partial_panel():
    assert fit((4, 2), PANELS[0]) == ((4, 2), (4, 6))


def test_common_policy_is_run_under_each_model_without_refitting():
    models = ((4, 2), (4, 6))
    tree = policy_for(models, 5, 1, "locked")
    assert tree is not None
    assert all(act(tree, 1, model, 7) == 0 for model in models)
    assert act(tree, 1, (4, 2), 7, shift=True) == 1


def test_never_calibrated_worlds_supply_actual_failure_witness():
    record = cell((4, 2), 0, "open")
    assert record["arms"]["flex"][1] == 0
    assert record["arms"]["flex"][2] != 0
    assert record["reserve_mask"] & (1 << 7)
    assert not record["reserve_mask"] & (1 << 4)
