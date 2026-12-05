"""JSON interface for the finite decision calibration planner."""

import argparse
import json
from pathlib import Path

from active_loop.calibration import Calibration, STRATEGIES, bit


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    plan = actions.add_parser("plan", help="continue from supplied observations")
    plan.add_argument("--observations", type=Path)
    simulate = actions.add_parser("simulate", help="audit a supplied sensor on the reserve set")
    truth = simulate.add_mutually_exclusive_group(required=True)
    truth.add_argument("--model", type=int, help="zero-based model index")
    truth.add_argument("--sensor", type=Path, help="path to an external binary sensor table")
    for action in (plan, simulate):
        action.add_argument("config", type=Path)
        action.add_argument("--strategy", choices=STRATEGIES, default="targeted")
        action.add_argument("--selective", action="store_true", help="allow abstention per deployment branch")
    args = parser.parse_args(argv)
    try:
        planner = Calibration(load(args.config), mode="selective" if args.selective else "full")
        if args.action == "plan":
            observations = load(args.observations) if args.observations else []
            result = planner.recommend(observations, args.strategy)
        else:
            if args.sensor:
                sensor = load(args.sensor)
            elif 0 <= args.model < len(planner.models):
                sensor = [bit(planner.models[args.model], world) for world in range(planner.width)]
            else:
                raise ValueError("--model must be an index into the config model list")
            result = planner.simulate(sensor, args.strategy)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    result["assumptions"] = "Finite, deterministic binary sensors, uniform model weights, unit-cost reads."
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
