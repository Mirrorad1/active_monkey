from experiments.exp291_motor_anchor_coverage import (
    cell,
    minimum_menu,
    policy,
    world_for,
)


def test_calibration_facts_are_hidden_from_episode_routes():
    world = world_for(5, (1, 2), "locked", 3)
    assert tuple(world.moves[state][0] - 9 for state in range(6, 9)) == (1, 0, 1)
    after_scan = world.moves[0][0]
    assert world.moves[after_scan][1] == after_scan


def test_legal_policy_differs_from_pooled_information():
    worlds = tuple(range(8))
    assert policy(worlds, (1, 2), 3, "locked", 2) is None
    assert policy(worlds, (1, 2), 3, "open", 2)[0] == "probe"


def test_coordinate_menus_can_require_multiple_anchors():
    # With only fact 1 observable, the two other coordinates need
    # different facts. The set cover must retain both rather than pick one.
    assert minimum_menu((1, 3, 5)) == (2, 4)
    assert minimum_menu((1, 2, 3)) is None


def test_exact_planner_confirms_one_fact_or_two_fact_cases():
    assert cell((1, 2), "locked", 2)["menu"] == (4,)
    assert cell((0, 1), "locked", 2)["menu"] == (2, 4)
