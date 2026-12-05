"""Exact decision-directed calibration over explicitly supplied binary tables."""

from dataclasses import dataclass
from itertools import product
from operator import and_, or_
from functools import reduce

STRATEGIES = ("targeted", "information")


def checked_bits(row, label, length=None):
    if (
        not isinstance(row, list) or not row
        or (length is not None and len(row) != length)
        or any(type(value) is not int or value not in (0, 1) for value in row)
    ):
        raise ValueError(f"{label} must be a nonempty binary table of the specified width")
    return sum(value << index for index, value in enumerate(row))


def checked_worlds(value, label, width):
    if (
        not isinstance(value, list)
        or any(type(world) is not int or not 0 <= world < width for world in value)
        or len(set(value)) != len(value)
    ):
        raise ValueError(f"{label} must contain distinct world indices")
    return tuple(value)


def bit(table, world):
    return (table >> world) & 1


@dataclass(frozen=True)
class Certificate:
    anchor: int
    decoder: tuple[int | None, ...]


@dataclass(frozen=True)
class Decision:
    covered: int
    reads: int
    query: int | None


class Calibration:
    """Use a uniform version space and unit-cost deterministic sensor reads."""

    def __init__(self, data, *, mode="full"):
        if mode not in ("full", "selective"):
            raise ValueError("mode must be full or selective")
        self.mode = mode
        required = {
            "models", "anchors", "target", "initial_queries", "adaptive_queries",
            "reserve", "max_adaptive_reads",
        }
        if not isinstance(data, dict) or set(data) != required:
            raise ValueError(f"config fields must be {', '.join(sorted(required))}")
        self.target = checked_bits(data["target"], "target")
        self.width = len(data["target"])
        self.full = (1 << self.width) - 1
        self.models = self._tables(data["models"], "models")
        self.anchors = self._tables(data["anchors"], "anchors")
        self.initial = checked_worlds(data["initial_queries"], "initial_queries", self.width)
        self.queries = tuple(sorted(checked_worlds(data["adaptive_queries"], "adaptive_queries", self.width)))
        self.reserve = checked_worlds(data["reserve"], "reserve", self.width)
        if not self.reserve or set(self.reserve) & set(self.initial + self.queries):
            raise ValueError("reserve must be nonempty and separate from queries")
        if set(self.initial) & set(self.queries):
            raise ValueError("initial and adaptive queries must be separate")
        self.budget = data["max_adaptive_reads"]
        if type(self.budget) is not int or not 0 <= self.budget <= len(self.queries):
            raise ValueError("max_adaptive_reads must be between zero and the number of legal queries")
        self._policies = {}
        self._partial_policies = {}
        self._decisions = {}

    def _tables(self, value, label):
        if not isinstance(value, list) or not value:
            raise ValueError(f"{label} must be a nonempty list of tables")
        tables = tuple(checked_bits(row, label, self.width) for row in value)
        if len(set(tables)) != len(tables):
            raise ValueError(f"{label} must not contain duplicate tables")
        return tables

    def _candidate_decoders(self, version):
        high = reduce(or_, version)
        low = self.full ^ reduce(and_, version)
        for anchor, high_anchor in enumerate(self.anchors):
            outcomes = []
            complete = True
            for anchor_states, probe_states in product((self.full ^ high_anchor, high_anchor), (low, high)):
                states = anchor_states & probe_states
                yes = states & self.target
                conflict = bool(yes and yes != states)
                complete &= not conflict
                outcomes.append(int(bool(yes)) if states and not conflict else None)
            yield Certificate(anchor, tuple(outcomes)), complete

    def _certificate(self, version):
        if version not in self._policies:
            self._policies[version] = next(
                (policy for policy, complete in self._candidate_decoders(version) if complete), None
            )
        return self._policies[version]

    def _partial_policy(self, version):
        if version not in self._partial_policies:
            def answered_pairs(policy):
                anchor = self.anchors[policy.anchor]
                return sum(
                    policy.decoder[2 * bit(anchor, world) + bit(model, world)] is not None
                    for model in version for world in range(self.width)
                )

            choices = ((policy, answered_pairs(policy)) for policy, _ in self._candidate_decoders(version))
            self._partial_policies[version] = max(choices, key=lambda choice: choice[1])
        return self._partial_policies[version]

    @staticmethod
    def _split(version, query):
        return tuple(tuple(model for model in version if bit(model, query) == label) for label in (0, 1))

    def _splits(self, version):
        for query in self.queries:
            low, high = self._split(version, query)
            if low and high:
                yield query, low, high

    def _possible(self, version):
        return any(self._certificate((model,)) is not None for model in version)

    def _targeted(self, version, remaining):
        key = (version, remaining)
        if key not in self._decisions:
            if self.mode == "selective":
                _, covered = self._partial_policy(version)
                stop = Decision(covered, 0, None)
            else:
                certified = self._certificate(version) is not None
                if certified or not remaining or not self._possible(version):
                    result = Decision(len(version) if certified else 0, 0, None)
                    self._decisions[key] = result
                    return result
                stop = Decision(0, 0, None)

            options = [stop]
            if remaining and stop.covered < len(version) * self.width:
                for query, low, high in self._splits(version):
                    children = (self._targeted(low, remaining - 1), self._targeted(high, remaining - 1))
                    options.append(Decision(
                        sum(child.covered for child in children),
                        len(version) + sum(child.reads for child in children),
                        query,
                    ))
            self._decisions[key] = min(
                options, key=lambda item: (-item.covered, item.reads, item.query if item.query is not None else -1),
            )
        return self._decisions[key]

    def _information_query(self, version):
        choices = ((min(len(low), len(high)), -query) for query, low, high in self._splits(version))
        best = max(choices, default=None)
        return -best[1] if best is not None else None

    def _selective_result(self, result, version, remaining):
        certificate, covered = self._partial_policy(version)
        compatible = len(version) * self.width
        result["coverage"] = {
            "answerable_pairs": covered,
            "compatible_pairs": compatible,
            "world_count": self.width,
        }
        query = self._targeted(version, remaining).query
        if query is not None:
            if result["strategy"] == "information":
                query = self._information_query(version)
            return result | {"status": "query", "next_query": query}
        status = "certified" if covered == compatible else "partial" if covered else "abstained"
        return result | {
            "status": status,
            "certificate": {"anchor": certificate.anchor, "decoder": list(certificate.decoder)},
        }

    def _history(self, observations):
        if not isinstance(observations, list):
            raise ValueError("observations must be a list of [world, bit] pairs")
        version = self.models
        seen = set()
        for index, pair in enumerate(observations):
            if (
                not isinstance(pair, list) or len(pair) != 2
                or type(pair[0]) is not int or type(pair[1]) is not int or pair[1] not in (0, 1)
            ):
                raise ValueError("each observation must be a [world, bit] pair")
            query, response = pair
            if query in seen:
                raise ValueError("observations repeat a query")
            seen.add(query)
            if index < len(self.initial):
                if query != self.initial[index]:
                    raise ValueError("observations must begin with the required initial queries")
            elif query not in self.queries or index >= len(self.initial) + self.budget:
                raise ValueError("observation exceeds the adaptive query set or budget")
            version = tuple(model for model in version if bit(model, query) == response)
        return version

    def recommend(self, observations, strategy="targeted"):
        if strategy not in STRATEGIES:
            raise ValueError(f"strategy must be one of {', '.join(STRATEGIES)}")
        version = self._history(observations)
        result = {
            "strategy": strategy,
            "reads": len(observations),
            "remaining_models": [index for index, model in enumerate(self.models) if model in version],
        }
        if self.mode == "selective":
            result["mode"] = self.mode
        if not version:
            return result | {"status": "inconsistent"}
        if len(observations) < len(self.initial):
            return result | {"status": "query", "next_query": self.initial[len(observations)]}
        remaining = self.budget - (len(observations) - len(self.initial))
        if self.mode == "selective":
            return self._selective_result(result, version, remaining)
        certificate = self._certificate(version)
        if certificate is not None:
            return result | {
                "status": "certified",
                "certificate": {"anchor": certificate.anchor, "decoder": list(certificate.decoder)},
            }
        if not self._possible(version):
            return result | {"status": "impossible"}
        if not remaining:
            return result | {"status": "budget_exhausted"}
        if strategy == "targeted":
            query = self._targeted(version, remaining).query
            if query is None and next(self._splits(version), None) is not None:
                return result | {"status": "no_gain"}
        else:
            query = self._information_query(version)
        if query is None:
            return result | {"status": "unresolved"}
        return result | {"status": "query", "next_query": query}

    def simulate(self, sensor, strategy="targeted"):
        truth = checked_bits(sensor, "simulation sensor", self.width)
        observations = []
        while True:
            result = self.recommend(observations, strategy)
            if result["status"] != "query":
                break
            query = result["next_query"]
            observations.append([query, bit(truth, query)])
        errors = None
        if self.mode == "selective":
            predictions = self._reserve_predictions(result.get("certificate"), truth)
            result["reserve_answered"] = [world for world, value in predictions.items() if value is not None]
            result["reserve_abstentions"] = [world for world, value in predictions.items() if value is None]
            errors = [
                world for world, value in predictions.items()
                if value is not None and value != bit(self.target, world)
            ]
        elif result["status"] == "certified":
            errors = [
                world for world, value in self._reserve_predictions(result["certificate"], truth).items()
                if value != bit(self.target, world)
            ]
        return result | {
            "observations": observations,
            "reserve": list(self.reserve),
            "reserve_errors": errors,
            "true_model_in_class": truth in self.models,
        }

    def _reserve_predictions(self, certificate, truth):
        if certificate is None:
            return dict.fromkeys(self.reserve)
        anchor = self.anchors[certificate["anchor"]]
        decoder = certificate["decoder"]
        return {world: decoder[2 * bit(anchor, world) + bit(truth, world)] for world in self.reserve}
