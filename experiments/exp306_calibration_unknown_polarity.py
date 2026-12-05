"""Exp 306 predeclaration. Save reads when a sensor law is unknown.

Reuse the two Exp 305 polarity supports, tasks, basis, reserve,
calibration sites and anchors exactly. The law identity is hidden.
Compile exact partial decoders on the deduplicated union. Evaluate
both sides of all Exp 305 pairs and the same 811 confirmation pairs.
This is a new policy comparison on the already audited test banks.

Compare exact anchor-only, optimal union singleton, a fixed union
pair (7,11), and an adaptive union policy that reads site 11 first.
If its signal is zero, read site 7 and use the fixed pair's decoder.
If its signal is one, stop and use the union decoder with only site
11. The adaptive arm uses no other inputs. Also report a descriptive
known-law oracle using the original direct singleton and parity pair.
All sensor arms use exactly one reserve sensor bit per opportunity
and one supplied anchor bit with no position input. Count calibration
reads separately, with four basis reads before every diagnostic arm.

Show a conflicting pair of compatible reserves after every legal
non-reserve reading is known in an ambiguous case. This witness
must share the basis, all diagnostic readings, chosen anchor bit
and sensed bit at the reserve decision, and have opposite targets.

Hypothesis: all union arms make zero wrong answers on both complete
supports. On each confirmation side, the adaptive policy matches
the fixed pair's answer and wrong masks for every sensor and task;
beats the optimal singleton by at least one correct answer per
sensor in aggregate; and uses at most seven extra calibration reads
per four sensor-task cells compared with two per cell for fixed.
The complete-support audit tests exactness and reports the full
coverage and cost. Falsifier: any failed conjunct or absent collision
witness. INVALID if the frozen inputs or membership change, or if a
policy uses any forbidden observation, wrong cost or hidden law label.
The oracle comparison is descriptive. No claims beyond these supplied
deterministic supports and trusted basis, anchor and task definitions.
"""


import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter, process_time

from experiments import exp305_calibration_polarity_support as polarity

access = polarity.access
Q, R = polarity.Q, polarity.R
ARMS = ("anchor_only", "singleton", "fixed_pair", "adaptive", "oracle")
RECEIPT = Path(__file__).resolve().parent / "outputs" / "exp305.txt"


def adaptive_certificate(basis, tables, observe):
    agreement = observe(R) == 0
    if agreement:
        return tables[Q, R][basis + (observe(Q), 0)][0]
    return tables[R,][basis + (1,)][0]


def score(truth, task, target, compiled, anchor_only, oracle, law):
    tables, queries = compiled
    basis = polarity.previous.signature(truth, access.BASIS)
    query = queries[task, basis][0]
    task_tables = {sites: grouped[task] for sites, grouped in tables.items()}
    reads = []

    def observe(site):
        reads.append(site)
        return polarity.bit(truth, site)

    adaptive = adaptive_certificate(basis, task_tables, observe)
    expected = [R] if polarity.bit(truth, R) else [R, Q]
    if reads != expected:
        raise ValueError("adaptive read trace disagrees with its declared interface")
    union_certs = (
        anchor_only,
        task_tables[query,][basis + (polarity.bit(truth, query),)][0],
        task_tables[Q, R][basis + tuple(polarity.bit(truth, site) for site in (Q, R))][0],
        adaptive,
    )
    masks = tuple(polarity.previous.evaluate(cert, access.ANCHOR_BITS, target, truth, access.RESERVE)
                  for cert in union_certs)
    oracle_mask = polarity.decode(truth, task, target, anchor_only, oracle)[2 + law]
    return (*masks, oracle_mask), (0, 1, 2, len(reads), 1 + law)


def find_collision(support, tasks, compiled):
    tables, _ = compiled
    for transcript, bank in sorted(polarity.transcript_groups(support, polarity.MENU).items()):
        basis = transcript[:len(access.BASIS)]
        encoded = transcript[len(access.BASIS):]
        if not encoded[polarity.MENU.index(R)]:
            continue
        for task, target in tasks.items():
            cert = tables[R,][task][basis + (1,)][0]
            anchor = access.ANCHOR_BITS[cert.anchor]
            seen = {}
            for truth in sorted(bank):
                for world in access.RESERVE:
                    key = polarity.bit(anchor, world), polarity.bit(truth, world)
                    label = polarity.bit(target, world)
                    other = seen.get((*key, 1 - label))
                    if other is not None and truth != other[0] and cert.decoder[2 * key[0] + key[1]] is None:
                        return {
                            "transcript": transcript, "task": task, "anchor": cert.anchor, "input": key,
                            "examples": (other, (truth, world, label)),
                        }
                    seen.setdefault((*key, label), (truth, world, label))
    return None


def run(smoke):
    wall, cpu = perf_counter(), process_time()
    previous = json.loads(RECEIPT.read_text())
    histories = [tuple(history) for history in previous["histories"]]
    tasks = previous["tasks"]
    if (tasks != {task: polarity.checked_bits(row, "task") for task, row in access.TASKS.items()}
        or previous["anchors"] != list(access.ANCHOR_BITS)
        or previous["basis"] != list(access.BASIS)
        or previous["reserve"] != list(access.RESERVE)
        or previous["menu"] != list(polarity.MENU)
        or (previous["q"], previous["r"]) != (Q, R)):
        raise ValueError("archived task or sensor interface changed")

    pairs = polarity.make_pairs(histories)
    direct, parity = zip(*pairs, strict=True)
    if len(set(direct)) != len(pairs) or len(set(parity)) != len(pairs):
        raise ValueError("invalid frozen pairs")
    prior = set(previous["prior_truths"])
    fresh_pairs = [(left, right) for left, right in pairs if left not in prior and right not in prior]
    if not fresh_pairs or fresh_pairs != [tuple(row[:2]) for row in previous["fresh_pair_scores"]]:
        raise ValueError("frozen confirmation pairs changed")
    fresh = set(fresh_pairs)
    previous_oracle = {tuple(row[:2]): tuple(row[2:]) for row in previous["fresh_pair_scores"]}
    support = sorted(set(direct) | set(parity))
    compiled = polarity.compile_family(support, tasks, histories)
    oracles = [polarity.compile_family(bank, tasks, histories) for bank in (direct, parity)]
    anchor_only = {task: polarity.previous.anchor_reference(target) for task, target in tasks.items()}
    totals = {
        scope: {law: {arm: [0, 0, 0, 0, 0] for arm in ARMS} for law in polarity.FAMILIES}
        for scope in ("full", "confirmation")
    }
    differences = {scope: dict.fromkeys(polarity.FAMILIES, 0) for scope in totals}
    by_r = {
        name: {arm: [0, 0] for arm in ARMS} for name in ("agreement", "ambiguity")
    }
    for pair in pairs[:32] if smoke else pairs:
        is_fresh = pair in fresh
        for law, (truth, name, oracle) in enumerate(zip(pair, polarity.FAMILIES, oracles, strict=True)):
            table = {arm: [0, 0, 0] for arm in ARMS}
            condition = "ambiguity" if polarity.bit(truth, R) else "agreement"
            changed = 0
            for task, target in tasks.items():
                masks, reads = score(truth, task, target, compiled, anchor_only[task], oracle, law)
                changed += masks[2] != masks[3]
                for arm, (answered, wrong), extra in zip(ARMS, masks, reads, strict=True):
                    if wrong & ~answered or answered & ~polarity.RESERVE_MASK:
                        raise ValueError("invalid outcome masks")
                    correct = (answered & ~wrong).bit_count()
                    table[arm][0] += correct
                    table[arm][1] += wrong.bit_count()
                    table[arm][2] += extra
                    if is_fresh:
                        by_r[condition][arm][0] += correct
                        by_r[condition][arm][1] += 1
            if is_fresh and table["oracle"][0] != previous_oracle[pair][law]:
                raise ValueError("oracle differs from frozen Exp 305 scores")
            for scope in (("full", "confirmation") if is_fresh else ("full",)):
                differences[scope][name] += changed
                for arm, (correct, wrong, extra) in table.items():
                    for column, value in enumerate((correct, wrong, int(wrong > 0), extra, len(tasks))):
                        totals[scope][name][arm][column] += value
    return {
        "scope": "timing sample" if smoke else "complete matched law-unknown audit",
        "basis": access.BASIS, "reserve": access.RESERVE, "menu": polarity.MENU,
        "histories": histories, "q": Q, "r": R, "tasks": tasks, "anchors": access.ANCHOR_BITS,
        "prior_truths": sorted(prior), "confirmation_pair_count": len(fresh_pairs),
        "full_pair_count": len(pairs), "union_count": len(support), "totals": totals,
        "aggregate_columns": ("correct", "wrong", "failed_sensors", "extra_reads", "task_cells"),
        "adaptive_fixed_mask_differences": differences,
        "confirmation_by_r": by_r, "condition_columns": ("correct", "task_cells"),
        "collision": find_collision(support, tasks, compiled),
        "source_sha256": {
            name: sha256(Path(path).read_bytes()).hexdigest()
            for name, path in (("runner", __file__), ("exp305", RECEIPT), ("compiler", polarity.__file__))
        },
        "wall_seconds": perf_counter() - wall, "cpu_seconds": process_time() - cpu,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    print(json.dumps(run(parser.parse_args().smoke), sort_keys=True))
