from experiments.exp297_calibration_selective_guard import Selective, evaluate


def test_selective_decoder_abstains_only_on_conflicting_branches():
    planner = Selective((0b1100, 0b1110), (0b1010,), 0b1100, 4, (0, 2))
    policy = planner.policy(planner.models)
    assert policy.anchor == 0
    assert policy.decoder == (0, 1, 0, None)
    answered, errors = evaluate(policy, planner.anchors, planner.target, 0b1100, (0, 1, 2, 3))
    assert answered == 0b0111
    assert errors == 0


def test_adaptive_stops_without_extra_reads_if_anchor_answers_task():
    planner = Selective((0b1100, 0b1110), (0b1010,), 0b1010, 4, (0, 2))
    assert planner.decision(planner.models, 2).query is None
    assert planner.decision(planner.models, 2).covered == 8
