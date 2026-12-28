"""Audit immediate dispatch on the observed activation trace without PyTorch."""

from collections import Counter
import json
from statistics import median

from layout_advice_test import ROOT, optima
from layout_alphabets import panel
from layout_conflict_bound import check_feasible
from layout_immediate import compile_immediate, audit_policy
from layout_lookahead import offline, transitions


def price(game, word, route):
    layers, end, layout = game
    total = 0
    for table, m, k in zip(layers, word, route, strict=True):
        (c, layout), = [(v, f) for v, f, idx in table[layout][m] if idx == k]
        total += c
    return total+end[layout]


def check_case(game, policy, run):
    word = run["word"]
    assert [7 if r < 0.9 else 2 if r > 1.1 else 6 for r in run["ratios"]] == word
    p, naive = game[2], game[2]
    choices = []
    for i, (row, m, k) in enumerate(zip(policy, word, run["emitted"], strict=True)):
        p, issued = row[p, m]
        assert issued == k
        _, naive, kernel = min((c+(game[1][f] if i == 11 else 0), f, j)
                               for c, f, j in game[0][i][naive][m])
        choices.append(kernel)
    target = run["optimum_ns"]
    assert optima(game, word)[0] == price(game, word, run["emitted"]) == target
    assert offline(*game, word) == (target, run["offline"])
    assert price(game, word, choices) == run["greedy_ns"] >= target
    assert len(bytes.fromhex(run["digest"])) == 32
    return run["greedy_ns"]-target


def greedy_worst(game, plan):
    layers, end, start = game
    live = {(start, start): (0, ())}
    for i, (table, masks) in enumerate(zip(layers, plan, strict=True)):
        nxt = {}
        for (x, y), (gap, prefix) in live.items():
            for m in masks:
                c, f, _ = min((v+(end[q] if i == 11 else 0), q, k)
                              for v, q, k in table[x][m])
                for other, g, _ in table[y][m]:
                    value = gap+c-other-(end[g] if i == 11 else 0)
                    item = value, prefix+(m,)
                    nxt[f, g] = max(nxt.get((f, g), item), item)
        live = nxt
    return max(live.values())


def main():
    report = json.loads((ROOT/"immediate"/"replay.json").read_bytes())
    policy = json.loads((ROOT/"synthesis.json").read_text())
    plan = policy["alphabet"]["common"]["plan"]
    structural = policy["int8"]["common"]["plan"]
    archive = {key: item for key, k, item in panel() if k == "axis"}
    records = report["records"]
    assert set(records) == set(archive) | {f"new-axis-{t}-{j}" for t in (1, 2) for j in (0, 1)}
    for fresh in (False, True):
        tally = Counter()
        words = set()
        gains = []
        for name, row in records.items():
            if name.startswith("new-") != fresh:
                continue
            raw = row["prices"] if fresh else archive[name]
            game = transitions("axis", raw["rows"], raw["final_ns"])[:3]
            base = compile_immediate(game, structural)
            audit_policy(game, structural, base)
            dispatcher = compile_immediate(game, plan)
            assert row["admissible"] == (dispatcher is not None)
            assert row["admissible"] == ("trials" in row)
            if dispatcher is None:
                assert fresh
                print("requires re-synthesis", name)
                continue
            audit_policy(game, plan, dispatcher)
            check_feasible(game, plan)
            gap, word = greedy_worst(game, plan)
            all_gap, _ = greedy_worst(game, [range(8)]*12)
            print("greedy worst", name, gap, all_gap, word)
            assert gap >= 0 and all_gap >= gap
            tally["worst above zero"] += gap > 0
            tally["profiles"] += 1
            assert len(row["trials"]) == 10
            for record in row["trials"].values():
                excess = check_case(game, dispatcher, record)
                if excess > 0:
                    gains.append(excess)
                words.add(tuple(record["word"]))
                tally["cases"] += 1
                tally["route differences"] += record["offline"] != record["emitted"]
                tally["output differences"] += record["diff"] != 0
        print("new" if fresh else "original", tally, "distinct", len(words))
        if gains:
            print("greedy worse", len(gains), "min/median/max ns", min(gains), median(gains), max(gains))


if __name__ == "__main__":
    main()
