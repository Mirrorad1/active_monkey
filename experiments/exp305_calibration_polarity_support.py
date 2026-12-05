"""Exp 305 predeclaration. Test which readings certify sensor polarity.

Keep the Exp 304 basis, reserve, candidate query sites, tasks and anchor
menu. For each guarded-compatible basis history let k be its count of
leading zero bits. Let the nominal reserve code be a rising step with
either k-1 or k leading zeros, then XOR every reserve bit with a common
polarity bit. Basis bits stay unchanged. The boundary choice and the
polarity are both free. Free every candidate diagnostic bit except
site 7. In the direct family site 7 equals polarity; in the parity
family site 7 XOR site 11 equals polarity. Pair on the complete common
latent tuple. Thus the twins match on reserve and differ only in site 7
when site 11 is one. Across the full families both corresponding basis
and reserve marginals and complete diagnostic-word marginals match.

Use the supplied complete support to compile each policy. Score first
on fresh evaluation pairs, keeping only pairs whose two tables are
outside the Exp 304 prior and all three Exp 303 evaluated banks. Fresh
means new truth tables relative to those studies, within known support.
Score the two full supports as correctness controls. Freeze all laws
and comparison criteria before computing fresh outcomes.

Per task and transcript, choose the supplied anchor and a partial
decoder of its bit and the current reserve sensor bit to maximize
correct coverage on the surviving support. Answer only if every
compatible occurrence of that input has the same target label.
Ties choose the earliest anchor. Compare anchor-only (no calibration
or sensor read), basis-plus-sensor (four calibration reads), best
one-extra-read (any legal site, maximize support coverage per task and
basis history, tie lowest site), and fixed pair (7,11) plus basis.
Every sensor arm uses one deployment sensor bit and no position index.
Record an explicit same-input, opposite-label collision from the
parity one-read arm. Report direct one-read policy applied to the
parity twin as a descriptive fault-law transfer check.

Hypothesis: all within-family comparisons make zero errors on their
full supports. In fresh pairs, direct one-read beats its anchor-only
and basis-plus-sensor controls by at least one extra correct answer per
sensor in aggregate; parity basis-plus-sensor and one-read tie
anchor-only in aggregate; and parity two-read matches direct one-read
in the correct count of every fresh pair with a strict aggregate gain
over parity one-read.
Falsifier: any failed conjunct. INVALID for wrong bank construction or
membership, missing/duplicate pairs, unequal paired reserve truth,
mismatched marginals on complete support, missing read arms, or changed
legality, cost or information allowed by the interface. All results
concern deterministic synthetic sensor laws with supplied anchors.
"""


import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from time import perf_counter, process_time

from active_loop.calibration import Certificate, bit, checked_bits
from active_loop.calibration_support import restrict_answers
from experiments import exp304_calibration_support_certificate as previous

access = previous.access
Q, R = 7, 11
MENU = tuple(sorted(access.EXISTING + access.PROSPECTIVE))
RESERVE_MASK = previous.RESERVE_MASK
ARMS = ("anchor_only", "basis", "one", "two")
FAMILIES = ("direct", "parity")
RECEIPT = Path(__file__).resolve().parent / "outputs" / "exp304.txt"


def bitmask(sites, values):
    return sum(value << site for site, value in zip(sites, values, strict=True))


def make_pairs(histories):
    free = tuple(site for site in MENU if site != Q)
    pairs = []
    for readings in histories:
        zeros = readings.count(0)
        if not 0 < zeros < len(readings) or readings != (0,) * zeros + (1,) * (len(readings) - zeros):
            raise ValueError("basis history is not a rising step")
        basis = bitmask(access.BASIS, readings)
        for cut, polarity in product((zeros - 1, zeros), (0, 1)):
            reserve = bitmask(access.RESERVE, (int(i >= cut) ^ polarity for i in range(len(access.RESERVE))))
            for digits in product((0, 1), repeat=len(free)):
                other = bitmask(free, digits)
                direct = basis | reserve | other | (polarity << Q)
                parity = direct ^ (bit(other, R) << Q)
                pairs.append((direct, parity))
    return pairs


def best_decoder(bank, target, *, anchors=access.ANCHOR_BITS, reserve=access.RESERVE):
    """Find the earliest anchor with greatest exact reserve coverage."""
    counts = {}
    for world in reserve:
        ones = sum(bit(truth, world) for truth in bank)
        counts[world] = len(bank) - ones, ones
    low = sum(1 << world for world, support in counts.items() if support[0])
    high = sum(1 << world for world, support in counts.items() if support[1])

    def candidates():
        for index, anchor in enumerate(anchors):
            _, zeros = restrict_answers(
                Certificate(index, (0,) * 4), anchor=anchor, target=target, low=low, high=high,
            )
            _, ones = restrict_answers(
                Certificate(index, (1,) * 4), anchor=anchor, target=target, low=low, high=high,
            )
            decoder = tuple(zero if zero is not None else one
                            for zero, one in zip(zeros.decoder, ones.decoder, strict=True))
            score = sum(weight for world, weights in counts.items() for signal, weight in enumerate(weights)
                        if decoder[2 * bit(anchor, world) + signal] is not None)
            yield Certificate(index, decoder), score

    return max(candidates(), key=lambda candidate: candidate[1])


def transcript_groups(bank, sites):
    groups = defaultdict(list)
    for truth in bank:
        groups[previous.signature(truth, (*access.BASIS, *sites))].append(truth)
    return groups


def compile_family(bank, tasks, histories):
    tables = {}
    for sites in [(), *((q,) for q in MENU), (Q, R)]:
        groups = transcript_groups(bank, sites)
        tables[sites] = {
            task: {reading: best_decoder(group, target) for reading, group in groups.items()}
            for task, target in tasks.items()
        }
    queries = {}
    for task in tasks:
        for history in histories:
            site_scores = {
                q: sum(tables[q,][task][reading][1] for reading in (history + (0,), history + (1,)))
                for q in MENU
            }
            queries[task, history] = max(MENU, key=lambda q: (site_scores[q], -q)), site_scores
    return tables, queries


def decode(truth, task, target, anchor_only, compiled):
    tables, queries = compiled
    basis = previous.signature(truth, access.BASIS)
    query = queries[task, basis][0]
    certificates = (
        anchor_only,
        tables[()][task][basis][0],
        tables[query,][task][basis + (bit(truth, query),)][0],
        tables[Q, R][task][basis + (bit(truth, Q), bit(truth, R))][0],
    )
    return tuple(previous.evaluate(cert, access.ANCHOR_BITS, target, truth, access.RESERVE) for cert in certificates)


def collision(bank, tasks, compiled, histories):
    tables, queries = compiled
    for task, target in tasks.items():
        for basis in histories:
            query = queries[task, basis][0]
            groups = transcript_groups(bank, (query,))
            for signal in (0, 1):
                transcript = basis + (signal,)
                cert = tables[query,][task][transcript][0]
                anchor = access.ANCHOR_BITS[cert.anchor]
                first = {}
                for truth in groups[transcript]:
                    for world in access.RESERVE:
                        key = bit(anchor, world), bit(truth, world)
                        label = bit(target, world)
                        opposite = first.get((*key, 1 - label))
                        if opposite is not None and cert.decoder[2 * key[0] + key[1]] is None:
                            return {
                                "task": task, "basis": basis, "query": query, "signal": signal,
                                "anchor": cert.anchor, "input": key,
                                "examples": (opposite, (truth, world, label)),
                            }
                        first.setdefault((*key, label), (truth, world, label))
    return None


def run(smoke):
    wall, cpu = perf_counter(), process_time()
    previous_raw = json.loads(RECEIPT.read_text())
    if previous_raw["basis"] != list(access.BASIS) or previous_raw["reserve"] != list(access.RESERVE):
        raise ValueError("basis or reserve changed")
    if set(MENU) & set(access.BASIS + access.RESERVE) or Q not in MENU or R not in MENU:
        raise ValueError("invalid read sites")
    histories = sorted(access.groups(access.GUARDED))
    pairs = make_pairs(histories)
    direct, parity = zip(*pairs, strict=True)
    if min(len(set(direct)), len(set(parity))) != len(pairs):
        raise ValueError("duplicate paired truths")
    for left, right in pairs:
        if left ^ right != bit(right, R) << Q:
            raise ValueError("mismatched twins")
    for mask in (RESERVE_MASK, sum(1 << site for site in access.BASIS + MENU),
                 sum(1 << site for site in access.BASIS + access.RESERVE)):
        if Counter(t & mask for t in direct) != Counter(t & mask for t in parity):
            raise ValueError("paired families have unmatched marginals")
    prior = set(previous_raw["prior"]).union(*previous_raw["previous_families"].values())
    new_pairs = {(left, right) for left, right in pairs if left not in prior and right not in prior}
    if not new_pairs:
        raise ValueError("empty fresh paired bank")

    tasks = {task: checked_bits(values, "task") for task, values in sorted(access.TASKS.items())}
    anchor_only = {task: previous.anchor_reference(target) for task, target in tasks.items()}
    compiled = [compile_family(bank, tasks, histories) for bank in (direct, parity)]
    totals = {
        scope: {family: {arm: [0, 0, 0] for arm in ARMS} for family in FAMILIES}
        for scope in ("full", "fresh")
    }
    fresh_tasks = {
        family: {task: dict.fromkeys(ARMS, 0) for task in tasks} for family in FAMILIES
    }
    fresh_pair_scores, transfer = [], [0, 0, 0]
    transfer_example = None
    evaluation = pairs[:32] if smoke else pairs
    for pair in evaluation:
        fresh = pair in new_pairs
        correct_pair = []
        for truth, family, policy in zip(pair, FAMILIES, compiled, strict=True):
            table_counts = {arm: [0, 0] for arm in ARMS}
            for task, target in tasks.items():
                records = decode(truth, task, target, anchor_only[task], policy)
                for arm, (answered, wrong) in zip(ARMS, records, strict=True):
                    if answered & ~RESERVE_MASK or wrong & ~answered:
                        raise ValueError("invalid reserve masks")
                    correct = (answered & ~wrong).bit_count()
                    table_counts[arm][0] += correct
                    table_counts[arm][1] += wrong.bit_count()
                    if fresh:
                        fresh_tasks[family][task][arm] += correct
            for scope in (("full", "fresh") if fresh else ("full",)):
                for arm, (correct, wrong) in table_counts.items():
                    totals[scope][family][arm][0] += correct
                    totals[scope][family][arm][1] += wrong
                    totals[scope][family][arm][2] += int(bool(wrong))
            correct_pair.append(table_counts["one" if family == "direct" else "two"][0])
        if fresh:
            fresh_pair_scores.append((*pair, *correct_pair))
            wrong_sensor = False
            for task, target in tasks.items():
                answered, wrong = decode(pair[1], task, target, anchor_only[task], compiled[0])[2]
                transfer[0] += (answered & ~wrong).bit_count()
                transfer[1] += wrong.bit_count()
                wrong_sensor |= bool(wrong)
                if wrong and transfer_example is None:
                    transfer_example = (*pair, task, wrong)
            transfer[2] += int(wrong_sensor)
    return {
        "scope": "timing sample" if smoke else "full paired supports and fresh paired audit",
        "worlds": access.WORLDS, "basis": access.BASIS, "reserve": access.RESERVE, "menu": MENU,
        "histories": histories, "q": Q, "r": R, "tasks": tasks, "anchors": access.ANCHOR_BITS,
        "prior_truths": sorted(prior), "support_sizes": dict(zip(FAMILIES, (len(direct), len(parity)), strict=True)),
        "fresh_pair_scores": fresh_pair_scores, "totals": totals, "fresh_per_task_correct": fresh_tasks,
        "aggregate_columns": ("correct", "wrong", "failed_sensors"),
        "fresh_pair_columns": ("direct_truth", "parity_truth", "direct_one_correct", "parity_two_correct"),
        "singleton_choices": {
            family: [(*key, query, scores) for key, (query, scores) in sorted(policy[1].items())]
            for family, policy in zip(FAMILIES, compiled, strict=True)
        },
        "read_costs": {"anchor_only": (0, 0), "basis": (4, 1), "one": (5, 1), "two": (6, 1)},
        "read_cost_columns": ("calibration", "reserve_sensor"),
        "parity_collision": collision(parity, tasks, compiled[1], histories),
        "direct_one_on_parity": transfer, "transfer_example": transfer_example,
        "source_sha256": {
            name: sha256(Path(path).read_bytes()).hexdigest()
            for name, path in (("runner", __file__), ("earlier", RECEIPT), ("support", restrict_answers.__code__.co_filename))
        },
        "wall_seconds": perf_counter() - wall, "cpu_seconds": process_time() - cpu,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    print(json.dumps(run(parser.parse_args().smoke), sort_keys=True))
