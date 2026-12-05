import json
from pathlib import Path
import subprocess
import sys

import pytest

from active_loop.calibration import Calibration
from experiments.exp294_motor_anchor_joint_calibration import FACTS, NOMINAL, SENSORS


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = {
    "models": [[0, 0, 1, 1], [0, 1, 0, 1]],
    "anchors": [[0, 1, 0, 1]],
    "target": [0, 0, 1, 1],
    "initial_queries": [0],
    "adaptive_queries": [1],
    "reserve": [2, 3],
    "max_adaptive_reads": 1,
}


def test_plan_routes_only_on_observed_calibration_outcomes():
    planner = Calibration(FIXTURE)
    assert planner.recommend([])["next_query"] == 0
    assert planner.recommend([[0, 0]])["next_query"] == 1
    assert planner.recommend([[0, 0], [1, 0]])["status"] == "certified"
    assert planner.recommend([[0, 0], [1, 1]])["status"] == "impossible"
    assert planner.recommend([[0, 1]])["status"] == "inconsistent"


def test_simulation_reports_abstention_and_exposes_out_of_class_failure():
    planner = Calibration(FIXTURE)
    assert planner.simulate(FIXTURE["models"][1])["reserve_errors"] is None
    result = planner.simulate([0, 0, 0, 1])
    assert not result["true_model_in_class"]
    assert result["reserve_errors"] == [2]


def test_rejects_overlap_and_incorrect_history():
    with pytest.raises(ValueError, match="reserve"):
        Calibration(FIXTURE | {"reserve": [1, 2]})
    planner = Calibration(FIXTURE)
    with pytest.raises(ValueError, match="initial"):
        planner.recommend([[1, 0]])
    with pytest.raises(ValueError, match="repeat"):
        planner.recommend([[0, 0], [1, 0], [1, 0]])


def test_command_reads_a_config_and_emits_a_deployment_certificate(tmp_path):
    config = tmp_path / "config.json"
    config.write_text(json.dumps(FIXTURE))
    completed = subprocess.run(
        [sys.executable, "-m", "active_loop.cli.calibrate", "simulate", str(config), "--model", "0"],
        capture_output=True, text=True, check=True,
    )
    result = json.loads(completed.stdout)
    assert result["status"] == "certified"
    assert result["observations"] == [[0, 0], [1, 0]]
    assert result["reserve_errors"] == []


def bits(mask):
    return [(mask >> world) & 1 for world in range(16)]


def test_generic_planner_replays_every_frozen_exp295_adaptive_trace():
    raw = json.loads((ROOT / "experiments/outputs/exp295.txt").read_text())
    data = {
        "models": list(map(bits, SENSORS)),
        "anchors": [bits(NOMINAL[fact]) for fact in FACTS],
        "initial_queries": list(FACTS),
        "adaptive_queries": raw["queries"],
        "reserve": raw["reserve"],
        "max_adaptive_reads": 3,
    }
    planners = [Calibration(data | {"target": bits(target)}) for target in raw["answer_tables"]]
    for row in raw["cells"]:
        truth = bits(SENSORS[row["linear"] * 7 + raw["terms"].index(row["term"])])
        for method in ("targeted", "information"):
            reads, certified, wrong, trace = row["arms"][method]
            result = planners[row["task"] - 1].simulate(truth, method)
            assert result["reads"] == reads
            assert (result["status"] == "certified") == certified
            assert bool(result["reserve_errors"]) == wrong
            assert result["observations"][4:] == trace


def test_targeted_stops_when_no_read_can_certify_within_budget():
    config = {
        "models": [[0, 0, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0], [1, 1, 0, 0]],
        "anchors": [[0, 0, 0, 0]],
        "target": [1, 0, 0, 0],
        "initial_queries": [],
        "adaptive_queries": [0, 1],
        "reserve": [2, 3],
        "max_adaptive_reads": 1,
    }
    planner = Calibration(config)
    for model in config["models"]:
        result = planner.simulate(model)
        assert result["status"] == "no_gain"
        assert result["observations"] == []

    assert planner.recommend([], "information")["status"] == "query"
    assert Calibration(config | {"max_adaptive_reads": 2}).recommend([])["status"] == "query"
    unsplittable = config | {"adaptive_queries": [2], "reserve": [3]}
    assert Calibration(unsplittable).recommend([])["status"] == "unresolved"
