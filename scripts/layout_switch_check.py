"""Audit one-switch programs at the measured changes in the permitted price."""
from collections import Counter
import gzip
from itertools import product
from pathlib import Path
import json
from statistics import median

from layout_apply import configuration
from layout_hand_check import SAMPLE
from layout_lookahead import evaluate, offline
from layout_prefix_loss import offers
from layout_protect import study
from layout_query_check import requests
from layout_switch_table import compile_program
from layout_tail_check import cohort, execute, incumbent
from layout_veto import replay


ALLOWANCES = (0, 4074, 13380, 33654, 56056, 72771)
FOLDER = SAMPLE.parent/"allowances"


def compile_all():
    data = json.loads(Path("docs/layout-switch.json").read_bytes())
    toy = {"demo": configuration(data["profiles"]["demo"], 2)}
    for cap in (0, 2, 3):
        blob = compile_program(toy, [0, 0], 1, "demo", cap)
        for bits in product((0, 1), repeat=2):
            assert execute(blob, bits)[0] == (0, bits[1] if cap == 3 else 0)
    games = cohort()
    last = next(reversed(games))
    game, _, reference = study(2)
    assert game == games[last]
    plan = incumbent()
    choices = list(offers(games, plan, 7, [12]))
    caps = sorted({row["excess"] for row in choices if row["increase"] <= 0})
    assert tuple(caps) == ALLOWANCES
    controls = dict(fixed=reference["fixed"], continued=reference["feedback_protected"])
    # All words are checked against the policy, while price calculation
    # only needs to be repeated for distinct physical paths.
    for cap in caps:
        permitted = {(row["prefix"], row["block"]) for row in choices
                     if row["excess"] <= cap and row["increase"] <= 0}
        for name, g in games.items():
            blob = compile_program(games, plan, 7, name, cap, [12])
            changed = worst = 0
            seen = set()
            for bits in product((0, 1), repeat=12):
                ref = tuple(m*b for m, b in zip(plan, bits, strict=True))
                masks, kernels, tests = execute(blob, bits)
                sites = [i for i in range(7, 12) if (ref[:6], i) in permitted]
                at = next((i for i in sites if bits[i-1]), 12)
                expected = list(ref)
                if at < 12:
                    expected[at-1] = 7
                    changed += 1
                assert masks == tuple(expected) and tests == 2+sum(i <= at for i in sites)
                pair = masks, tuple(kernels)
                if pair in seen:
                    continue
                seen.add(pair)
                price = evaluate(*g, masks, kernels)
                loss = price-offline(*g, masks)[0]
                assert 0 <= loss <= cap and price <= offline(*g, ref)[0]
                worst = max(worst, loss)
            if name == last:
                controls["once" if not cap else str(cap)] = blob
            if name == next(iter(games)):
                coverage, peak = changed, worst
            else:
                assert changed == coverage
                peak = max(peak, worst)
        assert peak == cap
        print("budget bound", cap, coverage, peak)
    assert {k: v.hex() for k, v in controls.items()} == json.loads((FOLDER/"tables.json").read_bytes())
    return game, controls


def check():
    game, tables = compile_all()
    prior = {k: bytes.fromhex(v) for k, v in json.loads((SAMPLE/"tables.json").read_bytes()).items()}
    assert (SAMPLE/"environment.txt").read_bytes() == (FOLDER/"environment.txt").read_bytes()
    for key in ("fixed", "continued"):
        assert prior[key] == tables[key]
    # Two compilers can number states differently. Compare the decisions
    # seen by the application, including which activation tests it pays for.
    for key in ("fixed", "once", "continued"):
        differences = Counter()
        for word in range(1 << 12):
            masks, route = replay(tables[key], word)
            old_masks, old_route = replay(prior[key], word)
            differences["masks"] += masks != old_masks
            differences["route"] += route != old_route
            differences["tests"] += requests(prior[key], word) != requests(tables[key], word)
        print("budget programs", key, sorted(differences.items()))
    agreement = Counter()
    repeats = Counter()
    drift = Counter()
    groups = {k: [] for k in (*tables, "fp32")}
    with gzip.open(SAMPLE/"final.jsonl.gz") as first, gzip.open(FOLDER/"final.jsonl.gz") as second:
        for x, y in zip(first, second, strict=True):
            image, label, rank, old = json.loads(x)
            n, target, k, row = json.loads(y)
            assert (image, label, rank) == (n, target, k) and set(row) == set(groups)
            for key, (votes, tests, prediction, price, optimum, ns) in row.items():
                assert 0 <= prediction < 1000 and 0 <= votes <= tests < 2048 and not (votes & ~tests)
                assert len(ns) == 3 and min(ns) > 0
                masks = [0]*12
                if key == "fp32":
                    assert tests == 0 and price == optimum
                else:
                    masks, path = replay(tables[key], votes)
                    assert price == evaluate(*game, masks, path)
                    assert tests == requests(tables[key], votes)
                    assert price <= row["fixed"][3]
                assert optimum == offline(*game, masks)[0]
                assert 0 <= price-optimum <= (int(key) if key.isdigit() else 0)
                if key in old:
                    repeats[key] += old[key][:-1] == row[key][:-1]
                    drift[key, "top"] += old[key][2] != prediction
                    drift[key, "votes"] += old[key][:2] != [votes, tests]
                if key == "continued":
                    old_masks, old_path = replay(prior[key], old[key][0])
                    same = (old_masks, old_path) == (masks, path)
                    agreement[same, old[key][2] == prediction] += 1
                groups[key].append((prediction == label, prediction, masks, ns, price-optimum,
                                    tests.bit_count()))
    fixed = groups["fixed"]
    assert len(fixed) == 1369
    assert sum(agreement.values()) == len(fixed)
    print("budget transfer (same command sequence, same top prediction)", sorted(agreement.items()))
    print("budget overlap", sorted(repeats.items()), "differences", sorted(drift.items()))
    for key in map(str, ALLOWANCES[1:]):
        pairs = list(zip(groups["once"], groups[key], strict=True))
        assert not any(a[2] != c[2] and b[2] == c[2] for (a, b), c in zip(pairs, fixed, strict=True))
        more = [(a, b) for a, b in pairs if a[2] != b[2]]
        print("budget delta", key, "changed", len(more),
              "top", sum(a[1] != b[1] for a, b in more),
              "changed ratio", round(median(median(a[3])/median(b[3]) for a, b in more), 5) if more else 0,
              "sum ratio", round(sum(sum(a[3]) for a, _ in pairs)/sum(sum(b[3]) for _, b in pairs), 5),
              "round sums", [round(sum(a[3][i] for a, _ in pairs)/sum(b[3][i] for _, b in pairs), 5)
                             for i in range(3)])
    for key, entries in groups.items():
        pairs = list(zip(fixed, entries, strict=True))
        print("budget live", key, "correct", sum(x[0] for x in entries),
              "switch", sum(a[2] != b[2] for a, b in pairs),
              "different", sum(a[1] != b[1] for a, b in pairs),
              "fixed-only", sum(a[0] and not b[0] for a, b in pairs),
              "new-only", sum(b[0] and not a[0] for a, b in pairs),
              "ms", round(median(median(x[3]) for x in entries)/1e6, 4),
              "ratio", round(median(median(a[3])/median(b[3]) for a, b in pairs), 5),
              "above", sum(x[4] > 0 for x in entries),
              "calls", sum(x[5] for x in entries),
              "rounds", [round(median(a[3][i]/b[3][i] for a, b in pairs), 5)
                         for i in range(3)])


if __name__ == "__main__":
    check()
