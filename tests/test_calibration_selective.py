import json
from pathlib import Path
import subprocess
import sys

from active_loop.calibration import Calibration
from tests.test_calibration import FIXTURE


ROOT = Path(__file__).resolve().parents[1]


def test_partial_decoder_keeps_agreeing_branches_and_tallies_abstention():
    config = FIXTURE | {"max_adaptive_reads": 0}
    result = Calibration(config, mode="selective").simulate(FIXTURE["models"][0])
    assert result["status"] == "partial"
    assert result["certificate"] == {"anchor": 0, "decoder": [None, 1, 0, None]}
    assert result["coverage"] == {"answerable_pairs": 2, "compatible_pairs": 8, "world_count": 4}
    assert result["reserve_answered"] == [2]
    assert result["reserve_abstentions"] == [3]
    assert result["reserve_errors"] == []


def test_cli_selective_reports_out_of_class_failure_separately(tmp_path):
    config = tmp_path / "config.json"
    config.write_text(json.dumps(FIXTURE | {"max_adaptive_reads": 0}))
    shifted = tmp_path / "sensor.json"
    shifted.write_text(json.dumps([0, 0, 0, 0]))
    execution = subprocess.run(
        [
            sys.executable, "-m", "active_loop.cli.calibrate", "simulate", str(config),
            "--sensor", str(shifted), "--selective",
        ],
        capture_output=True, text=True, check=True,
    )
    result = json.loads(execution.stdout)
    assert result["mode"] == "selective"
    assert not result["true_model_in_class"]
    assert result["reserve_answered"] == [3]
    assert result["reserve_abstentions"] == [2]
    assert result["reserve_errors"] == [3]


def bits(mask, width):
    return [(mask >> world) & 1 for world in range(width)]


def mask(worlds):
    return sum(1 << world for world in worlds)


def test_public_selective_interface_replays_exp297_decoders_traces_and_reserve_masks():
    raw = json.loads((ROOT / "experiments/outputs/exp297.txt").read_text())
    width = len(raw["worlds"])
    shared = {
        "models": [bits(model, width) for model in raw["guarded"]],
        "anchors": [bits(anchor, width) for anchor in raw["anchors"]],
        "reserve": raw["reserve"],
    }
    planners = {
        task: {
            arm: Calibration(shared | {
                "target": target, "initial_queries": initial, "adaptive_queries": queries,
                "max_adaptive_reads": budget,
            }, mode="selective")
            for arm, initial, queries, budget in (
                ("selective_prior", [0], [], 0),
                ("selective_fixed", [0, 4, 6], [], 0),
                ("selective_adaptive", [0], raw["queries"], 2),
            )
        }
        for task, target in raw["tasks"].items()
    }
    for row in raw["cells"]:
        truth = raw["nominal"][row["model"]]
        high, low = truth | (1 << 1), truth & ~(1 << 9)
        variants = (truth, high, low, high & ~(1 << 9))
        for arm, planner in planners[row["task"]].items():
            expected = row["arms"][arm]
            for variant, outcome in zip(variants, expected["outcomes"], strict=True):
                result = planner.simulate(bits(variant, width))
                assert result["certificate"] == expected["certificate"]
                assert result["observations"] == expected["observations"]
                assert result["reads"] == expected["reads"]
                assert [mask(result["reserve_answered"]), mask(result["reserve_errors"])] == outcome
                assert set(result["reserve_answered"] + result["reserve_abstentions"]) == set(raw["reserve"])
                assert not set(result["reserve_answered"]) & set(result["reserve_abstentions"])
            if expected["outside"] is not None:
                result = planner.simulate(bits(truth ^ (1 << 5), width))
                assert not result["true_model_in_class"]
                assert [mask(result["reserve_answered"]), mask(result["reserve_errors"])] == expected["outside"]


def test_selective_information_preserves_query_budget_and_zero_coverage_abstention():
    planner = Calibration(FIXTURE, mode="selective")
    result = planner.simulate(FIXTURE["models"][1], "information")
    assert result["observations"] == [[0, 0], [1, 1]]
    assert result["status"] == "abstained"
    assert result["certificate"] == {"anchor": 0, "decoder": [None] * 4}
    assert result["reserve_answered"] == []
    assert result["reserve_abstentions"] == [2, 3]
    assert result["reserve_errors"] == []
