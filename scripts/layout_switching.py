"""Audit precision interfaces when prices can change before every block."""

import json
from math import prod
from pathlib import Path
import sys

from layout_advice_test import ROOT
from layout_alphabets import panel
from layout_immediate import audit_policy, compile_immediate
from layout_immediate_check import greedy_worst
from layout_lookahead import transitions
from layout_synthesis import options, synthesize


def pool(games):
    """Fold restoration into the final block, keeping its profile index."""
    layers = []
    for i in range(12):
        table = [[], []]
        for rows, final, start in games:
            assert start == 0
            for p in (0, 1):
                for entries in rows[i][p]:
                    table[p].append([(v+(final[f] if i == 11 else 0), f, k)
                                     for v, f, k in entries])
        layers.append(table)
    return layers, (0, 0), 0


def lift(masks, count):
    return tuple(m+8*j for j in range(count) for m in masks)


def trace(games, plan):
    """Maximize greedy excess without expanding the alphabet or merging prices."""
    live = {(0, 0): 0}
    for i, masks in enumerate(plan):
        nxt = {}
        for (u, r), gap in live.items():
            for rows, terminal, _ in games:
                for m in masks:
                    def price(pair):
                        c, f, k = pair
                        return c+(terminal[f] if i == 11 else 0), f, k
                    val, f, _ = min(map(price, rows[i][u][m]))
                    for cost, g, _ in map(price, rows[i][r][m]):
                        candidate = gap+val-cost
                        nxt[f, g] = max(nxt.get((f, g), candidate), candidate)
        live = nxt
    return max(live.values())


def inspect(games, merged, plan):
    lifted = [lift(a, len(games)) for a in plan]
    policy = compile_immediate(merged, lifted)
    if policy is not None:
        audit_policy(merged, lifted, policy)
    gap, word = greedy_worst(merged, lifted)
    assert gap == trace(games, plan) >= 0
    return dict(words=prod(map(len, plan)), feasible=policy is not None,
                greedy_ns=gap, worst=[[m//8, m%8] for m in word])


def result(profiles):
    names = list(profiles)
    games = list(profiles.values())
    merged = pool(games)
    previous = json.loads((ROOT/"synthesis.json").read_text())
    old = previous["alphabet"]["common"]["plan"]
    rows = {"previous": inspect(games, merged, old),
            "full": inspect(games, merged, [range(8)]*12)}
    for mode in ("either", "alphabet"):
        groups = [lift(masks, len(games)) for masks in options(3, mode)]
        response = synthesize([merged], [groups]*12, prune=False)
        plan = [[m for m in a if m < 8] for a in response["plan"]]
        observation = inspect(games, merged, plan)
        assert observation["words"] * len(games)**12 == response["words"]
        assert observation["feasible"]
        rows[mode] = dict(plan=plan, **observation)
    print("profiles", len(games))
    for mode, data in rows.items():
        print(mode, data["words"], data["feasible"], data["greedy_ns"],
              ["".join(map(str, a)) for a in data.get("plan", [])], flush=True)
    return dict(profiles=names, **rows)


def main():
    profiles = {name: transitions(k, raw["rows"], raw["final_ns"])[:3]
                for name, k, raw in panel() if k == "axis"}
    base = result(profiles)
    records = json.loads((ROOT/"immediate"/"replay.json").read_bytes())["records"]
    for name, row in records.items():
        if "prices" in row:
            raw = row["prices"]
            profiles[name] = transitions("axis", raw["rows"], raw["final_ns"])[:3]
    assert len(profiles) == 20
    expanded = result(profiles)
    output = json.dumps(dict(original=base, expanded=expanded), indent=2)+"\n"
    if len(sys.argv) > 1:
        assert Path(sys.argv[1]).read_text() == output
    else:
        Path("switching.json").write_text(output)


if __name__ == "__main__":
    main()
