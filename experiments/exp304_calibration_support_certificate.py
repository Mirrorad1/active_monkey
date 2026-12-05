"""Exp 304 predeclaration. Can exact support checks replace a learned mask?

Keep the Exp 303 targeted and generic query maps, supplied guard,
tasks, reserve, and its targeted learned position mask. Compare six
arms: targeted, learned, exact-position, exact-observable, generic,
and anchor-only. For each targeted transcript treat both values of
each reserve sensor bit as possible. The four readings and diagnostic
site are disjoint from reserve, so either local value extends to a
full table. Exact-position suppresses a world if either value there
would produce a wrong answer. Exact-observable instead suppresses an
original decoder entry if any reserve world with that anchor bit and
sensor value would make the entry wrong. Keep the anchor and every
other original reachable answer. This arm uses the original
observations, without position at prediction time. Exact-position
and learned are position-aware references. Anchor-only picks the
earliest anchor with maximum reserve coverage using just consistent
target labels within the two anchor groups. It has no calibration
reads. All other arms use the archived four basis and one diagnostic
reads per task and the same reserve anchor and sensor inputs.

The full domain contains every 16-bit truth table whose basis history
occurs in the guard. Exhaustively audit each arm on it. The fresh
complement is the full domain minus the Exp 303 excluded truth list,
all three Exp 303 evaluated families and the Exp 303 development
tables. Report each previous family separately as a replay control.
No training or choice uses the fresh pool. For an unsupported basis
history the diagnostic maps are undefined and outside this claim.

Hypothesis: exact-observable produces zero wrong answers on the full
domain and retains at least 90 percent of the learned arm's correct
answers on the fresh complement, with positive learned coverage.
Falsifier: any failed conjunct. Check exact-position correctness and
all six arms' coverage and failures separately. Anchor-only and
generic are descriptive comparisons. INVALID on malformed or
missing keys, empty fresh bank, membership mismatch, extra reserve
information in exact-observable, read-budget mismatch, or failure
to reconstruct the frozen Exp 303 original and learned results.
The exact scope assumes a fixed sensor table and correct supplied
anchor and task labels. Exhaustive counts are uniform table counts,
with no claim about field frequencies.
"""


import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter, process_time

from active_loop.calibration import Certificate, bit, checked_bits
from active_loop.calibration_support import restrict_answers
from experiments import exp303_calibration_family_caps as previous
from experiments.exp297_calibration_selective_guard import evaluate
from experiments.exp298_calibration_fault_diagnostics import policy, signature

access = previous.access
RECEIPT = previous.budget.ROOT / "outputs" / "exp303.txt"
ARMS = ("targeted", "learned", "exact_position", "exact_observable", "generic", "anchor_only")
ARCHIVE_FAMILIES = ("window", "spike", "stress")
RESERVE = access.RESERVE
RESERVE_MASK = previous.RESERVE_MASK


def anchor_reference(target):
    candidates = []
    for index, anchor in enumerate(access.ANCHOR_BITS):
        decoder, covered = [], 0
        for states in (RESERVE_MASK & ~anchor, RESERVE_MASK & anchor):
            yes = states & target
            answer = int(bool(yes)) if states and yes in (0, states) else None
            decoder.extend((answer, answer))
            if answer is not None:
                covered += states.bit_count()
        candidates.append((covered, Certificate(index, tuple(decoder))))
    return max(candidates, key=lambda candidate: candidate[0])[1]


def compile_policies(maps, learned, targets):
    result = []
    for mapping in maps:
        menu = access.EXISTING + access.PROSPECTIVE
        if set(mapping) != {(task, readings) for task in targets for readings in access.groups(access.GUARDED)}:
            raise ValueError("incomplete archive policy map")
        planners = {task: access.make_planner(task, menu) for task in targets}
        records = {}
        for (task, readings), query in mapping.items():
            if query not in menu or query in RESERVE or query in access.BASIS:
                raise ValueError("invalid diagnostic site")
            basis = [[world, value] for world, value in zip(access.BASIS, readings, strict=True)]
            for signal in (0, 1):
                prediction = planners[task].recommend(basis + [[query, signal]])
                if prediction["reads"] != 5:
                    raise ValueError("diagnostic budget mismatch")
                records[task, readings, signal] = (query, prediction["reads"], policy(prediction))
        result.append(records)
    targeted, generic = result
    restrictions = {}
    for key, (_, _, certificate) in targeted.items():
        anchor = access.ANCHOR_BITS[certificate.anchor] if certificate is not None else 0
        position, observable = restrict_answers(
            certificate, anchor=anchor, target=targets[key[0]], low=RESERVE_MASK, high=RESERVE_MASK,
        )
        learned_mask = learned.get(key, 0)
        if (position | learned_mask) & ~RESERVE_MASK:
            raise ValueError("restriction contains non-reserve position")
        restrictions[key] = learned_mask, position, observable
    return targeted, generic, restrictions


def outcomes(truth, task, target, maps, targeted, generic, restrictions, anchor_only):
    readings = signature(truth, access.BASIS)
    key = task, readings, bit(truth, maps[0][task, readings])
    generic_key = task, readings, bit(truth, maps[1][task, readings])
    original = evaluate(targeted[key][2], access.ANCHOR_BITS, target, truth, RESERVE)
    learned, position, observable = restrictions[key]
    return (
        original,
        tuple(mask & ~learned for mask in original),
        tuple(mask & ~position for mask in original),
        evaluate(observable, access.ANCHOR_BITS, target, truth, RESERVE),
        evaluate(generic[generic_key][2], access.ANCHOR_BITS, target, truth, RESERVE),
        evaluate(anchor_only, access.ANCHOR_BITS, target, truth, RESERVE),
    )


def run(smoke):
    wall, cpu = perf_counter(), process_time()
    archived = json.loads(RECEIPT.read_text())
    if archived["basis"] != list(access.BASIS) or archived["reserve"] != list(RESERVE):
        raise ValueError("archived observations changed")
    tasks = {task: checked_bits(access.TASKS[task], "task") for task in archived["tasks"]}
    maps = [{(task, tuple(readings)): query for task, readings, query in rows} for rows in archived["query_maps"]]
    if len(maps) != 2:
        raise ValueError("expected two original query maps")
    learned = {(task, tuple(readings), signal): mask for task, readings, signal, mask in archived["suppression"][0]}
    targeted, generic, restrictions = compile_policies(maps, learned, tasks)
    anchor_only = {task: anchor_reference(target) for task, target in tasks.items()}
    archive = {
        truth: (name, prior_outcomes)
        for name in ARCHIVE_FAMILIES for truth, prior_outcomes in archived["fresh"][name]
    }
    if len(archive) != sum(len(archived["fresh"][name]) for name in ARCHIVE_FAMILIES):
        raise ValueError("archived families overlap")
    prior = set(archived["excluded_truths"])
    development = {truth for bank in archived["development"].values() for truth, _ in bank}
    if not development <= prior or prior.intersection(archive):
        raise ValueError("invalid archive exclusions")
    histories = set(access.groups(access.GUARDED))
    full = [truth for truth in range(1 << len(access.WORLDS)) if signature(truth, access.BASIS) in histories]
    if not set(archive) <= set(full) or len(full) != len(histories) * 2 ** (len(access.WORLDS) - len(access.BASIS)):
        raise ValueError("incomplete domain")
    banks = ("full", "prior", "fresh", *ARCHIVE_FAMILIES)
    counts = dict.fromkeys(banks, 0)
    totals = {name: {arm: [0, 0, 0, 0] for arm in ARMS} for name in banks}
    witness = {arm: None for arm in ARMS}
    if smoke:
        sample = {truth for name in ARCHIVE_FAMILIES for truth, _ in archived["fresh"][name][:8]}
        population = sorted(set(full[:64]) | sample)
    else:
        population = full
    for truth in population:
        previous_row = archive.get(truth)
        name = previous_row[0] if previous_row else "prior" if truth in prior else "fresh"
        table = {arm: [0, 0, 0] for arm in ARMS}
        for index, (task, target) in enumerate(tasks.items()):
            records = outcomes(truth, task, target, maps, targeted, generic, restrictions, anchor_only[task])
            if previous_row:
                archived_targeted, archived_generic = previous_row[1]
                if records[0] != tuple(archived_targeted[index]) or records[4] != tuple(archived_generic[index]):
                    raise ValueError("frozen Exp 303 raw outcome mismatch")
                key = previous.transcript(task, truth, maps[0])
                if records[1] != tuple(mask & ~learned.get(key, 0) for mask in archived_targeted[index]):
                    raise ValueError("frozen Exp 303 learned outcome mismatch")
            for arm, (answered, wrong) in zip(ARMS, records, strict=True):
                if answered & ~RESERVE_MASK or wrong & ~answered:
                    raise ValueError("invalid answer mask")
                table[arm][0] += (answered & ~wrong).bit_count()
                table[arm][1] += wrong.bit_count()
                table[arm][2] += len(RESERVE) - answered.bit_count()
                if wrong and witness[arm] is None:
                    witness[arm] = (truth, task, wrong)
        for group in ("full", name):
            counts[group] += 1
            for arm, (correct, wrong, abstained) in table.items():
                for column, value in enumerate((correct, wrong, abstained, int(bool(wrong)))):
                    totals[group][arm][column] += value
    if not smoke and not all(counts.values()):
        raise ValueError("empty exhaustive partition")

    return {
        "scope": "smoke timing probe" if smoke else "complete basis-compatible support",
        "worlds": access.WORLDS, "basis": access.BASIS, "reserve": RESERVE, "tasks": tasks,
        "anchors": access.ANCHOR_BITS, "guarded": access.GUARDED,
        "legal_queries": access.EXISTING + access.PROSPECTIVE,
        "prior": sorted(prior), "previous_families": {name: [row[0] for row in archived["fresh"][name]]
                                                      for name in ARCHIVE_FAMILIES},
        "targeted": [(*key, query, reads, asdict(certificate) if certificate is not None else None)
                     for key, (query, reads, certificate) in sorted(targeted.items())],
        "generic": [(*key, query, reads, asdict(certificate) if certificate is not None else None)
                    for key, (query, reads, certificate) in sorted(generic.items())],
        "restrictions": [(*key, old, position, asdict(observable) if observable is not None else None)
                         for key, (old, position, observable) in sorted(restrictions.items())],
        "anchor_only": {task: asdict(certificate) for task, certificate in anchor_only.items()},
        "calibration_reads": {arm: 0 if arm == "anchor_only" else 5 for arm in ARMS},
        "aggregate_columns": ("correct", "wrong", "abstained", "sensor_failures"),
        "counts": counts, "totals": totals, "first_error": witness,
        "source_sha256": {
            name: sha256(Path(path).read_bytes()).hexdigest()
            for name, path in (("runner", __file__), ("prior_receipt", RECEIPT), ("support", restrict_answers.__code__.co_filename))
        },
        "wall_seconds": perf_counter() - wall, "cpu_seconds": process_time() - cpu,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    print(json.dumps(run(parser.parse_args().smoke), sort_keys=True))
