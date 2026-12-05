from experiments.exp294_motor_anchor_joint_calibration import FACTS, fit, sensor
from experiments.exp295_motor_anchor_task_calibration import (
    PAIR_TASKS, adaptive, claim, decision, exact_policy, target_tables,
)


def test_pair_extensions_preserve_original_answer_tables():
    tables = target_tables()
    assert len(tables) == 35
    # First new task is AND of facts one and two, as a truth-table mask.
    assert tables[PAIR_TASKS[0] - 1] == 0b1000100010001000


def test_coordinate_task_stops_without_joint_observations():
    truth = sensor(0, 3)
    prior = fit(truth, FACTS)
    assert adaptive(truth, prior, 1, "targeted") == (4, 1, 0, ())
    assert adaptive(truth, prior, 1, "information") == (4, 1, 0, ())


def test_targeted_queries_certify_a_pair_task_without_guessing_sensor():
    truth = sensor(0, 3)
    prior = fit(truth, FACTS)
    task = PAIR_TASKS[0]
    assert claim(truth, task, exact_policy((truth,), task)) == (1, 0)
    reads, certified, wrong, trace = adaptive(truth, prior, task, "targeted")
    assert certified and not wrong
    assert reads == 4 + len(trace) == 6
    assert decision(prior, task, 3).certified >= 1
