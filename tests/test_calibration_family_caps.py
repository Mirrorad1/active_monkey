from experiments import exp303_calibration_family_caps as experiment


def test_joint_rejects_policy_when_one_family_fails():
    scores = {"window": [(55, 0, 0), (40, 0, 0)], "spike": [(50, 1, 1), (45, 0, 0)]}
    upper = {"window": [1, 1], "spike": [2, 1]}
    heldout = {"window": 5, "spike": 5}
    assert experiment.choose(scores, upper, heldout, ("window",)) == 0
    assert experiment.choose(scores, upper, heldout, ("window", "spike")) == 1
    assert experiment.choose(scores, upper, {"window": 4, "spike": 5}, ("window", "spike")) is None


def test_suppression_reuses_diagnostic_signal_and_counts_abstentions():
    maps = [{("task", (0, 0, 0, 0)): 7}]
    development = [(0, [[(34, 2)]])]
    blocked = experiment.learn_suppression(development, maps, ("task",))
    assert experiment.score_rows(development, maps, blocked, ("task",)) == [
        {"truth": 0, "scores": [(1, 1, 2), (1, 0, 3)]}
    ]
    new = [(128, [[(34, 2)]])]
    assert experiment.score_rows(new, maps, blocked, ("task",))[0]["scores"][1] == (1, 1, 2)
