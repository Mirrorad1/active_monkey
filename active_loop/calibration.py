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
    certified: int
    reads: int
    query: int | None


class Calibration:
    """Use a uniform version space and unit-cost deterministic sensor reads."""

    def __init__(self, data):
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
        self._decisions = {}

    def _tables(self, value, label):
        if not isinstance(value, list) or not value:
            raise ValueError(f"{label} must be a nonempty list of tables")
        tables = tuple(checked_bits(row, label, self.width) for row in value)
        if len(set(tables)) != len(tables):
            raise ValueError(f"{label} must not contain duplicate tables")
        return tables

    def _certificate(self, version):
        if version in self._policies:
            return self._policies[version]
        high = reduce(or_, version)
        low = self.full ^ reduce(and_, version)
        certificate = None
        for anchor, high_anchor in enumerate(self.anchors):
            outcomes = []
            for anchor_states, probe_states in product((self.full ^ high_anchor, high_anchor), (low, high)):
                states = anchor_states & probe_states
                yes = states & self.target
                if yes and yes != states:
                    break
                outcomes.append(int(bool(yes)) if states else None)
            else:
                certificate = Certificate(anchor, tuple(outcomes))
                break
        self._policies[version] = certificate
        return certificate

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
            if self._certificate(version) is not None:
                result = Decision(len(version), 0, None)
            elif not remaining or not self._possible(version):
                result = Decision(0, 0, None)
            else:
                options = []
                for query, low, high in self._splits(version):
                    children = (self._targeted(low, remaining - 1), self._targeted(high, remaining - 1))
                    options.append(Decision(
                        sum(child.certified for child in children),
                        len(version) + sum(child.reads for child in children),
                        query,
                    ))
                result = min(options, key=lambda item: (-item.certified, item.reads, item.query),
                             default=Decision(0, 0, None))
            self._decisions[key] = result
        return self._decisions[key]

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
        if not version:
            return result | {"status": "inconsistent"}
        if len(observations) < len(self.initial):
            return result | {"status": "query", "next_query": self.initial[len(observations)]}
        certificate = self._certificate(version)
        if certificate is not None:
            return result | {
                "status": "certified",
                "certificate": {"anchor": certificate.anchor, "decoder": list(certificate.decoder)},
            }
        if not self._possible(version):
            return result | {"status": "impossible"}
        remaining = self.budget - (len(observations) - len(self.initial))
        if not remaining:
            return result | {"status": "budget_exhausted"}
        if strategy == "targeted":
            query = self._targeted(version, remaining).query
        else:
            choices = ((min(len(low), len(high)), -query) for query, low, high in self._splits(version))
            best = max(choices, default=None)
            query = -best[1] if best is not None else None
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
        if result["status"] == "certified":
            certificate = result["certificate"]
            anchor = self.anchors[certificate["anchor"]]
            decoder = certificate["decoder"]
            errors = [
                world for world in self.reserve
                if decoder[2 * bit(anchor, world) + bit(truth, world)] != bit(self.target, world)
            ]
        return result | {
            "observations": observations,
            "reserve": list(self.reserve),
            "reserve_errors": errors,
            "true_model_in_class": truth in self.models,
        }
