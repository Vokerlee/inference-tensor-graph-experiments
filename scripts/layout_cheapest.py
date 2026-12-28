"""Exact comparison with the cheapest fixed masks for binary INT8 approvals.

Minimize the sum of profile prices over all profiles and all veto streams.
Ties are immaterial. No relative price scale or measured stream frequency
enters the objective. Do not interpret the sum as actual inference time.
"""
from collections import Counter
from functools import cache
import json
from pathlib import Path
import sys

from layout_branches import profiles
from layout_dominance import count_plans, synthesize, verify
from layout_portable import common, greatest, labeled
from layout_price_guard import Prices


def minimum(profiles, rows, allowed, n, prune=True):
    """Branch on fixed masks. Relax future choices per profile and prefix."""
    @cache
    def optimistic(j, s, i):
        if i == n:
            return 0
        # A vote is revealed here. Prices already include restoration.
        options = {}
        for m in allowed:
            step = profiles[j].move(i, s, m)
            if step is not None:
                price, t = step
                options[m] = (price << (n-i-1))+optimistic(j, t, i+1)
        return options[0]+min(options.values())

    @cache
    def expand(states):
        children = {}
        for m in allowed:
            after = {rows[s][a] for s in states for a in (0, m)}
            if None not in after:
                children[m] = tuple(sorted(after))
        return children

    @cache
    def count(states):
        if states == (0,):
            return 1
        return sum(count(t) for t in expand(states).values())

    def extend(i, m, frontiers):
        charged = remaining = 0
        new = []
        for j, hist in enumerate(frontiers):
            update = Counter()
            for s, frequency in hist.items():
                for a in (0, m):
                    price, t = profiles[j].move(i, s, a)
                    update[t] += frequency
                    charged += frequency*price
            new.append(update)
            remaining += sum(f*optimistic(j, s, i+1) for s, f in update.items())
        return charged << (n-i-1), remaining, new

    best = None
    visited = pruned = leaves = 0

    def search(prefix, states, frontiers, price):
        nonlocal best, visited, pruned, leaves
        visited += 1
        if len(prefix) == n:
            leaves += 1
            if best is None or price < best[0]:
                best = (price, prefix)
            return
        branches = []
        for m, dest in expand(states).items():
            added, tail, after = extend(len(prefix), m, frontiers)
            branches.append((price+added+tail, m, dest, after, price+added))
        for lo, m, dest, after, new_price in sorted(branches):
            if prune and best is not None and lo >= best[0]:
                pruned += count(dest)
                continue
            search(prefix+(m,), dest, after, new_price)

    initial = (len(rows)-1,)
    total = count(initial)
    search((), initial, [{t.initial: 1} for t in profiles], 0)
    assert total == pruned+leaves
    for func in (count, expand, optimistic):
        func.cache_clear()
    return dict(cost=best[0], plan=best[1], nodes=visited, pruned=pruned, leaves=leaves)


def run():
    base, extra = profiles()
    all_games = {**base, **extra, **labeled()}
    games = list(all_games.values())
    tables = [greatest(g)[0] for g in games]
    out = {}
    for key, group, menus in (("primary", games[-2:], tables[-2:]), ("full", games, tables)):
        rows = common(menus)
        n = len(group[0][0])
        profiles_j = [Prices(g, t, (0,)*n) for g, t in zip(group, menus, strict=True)]
        for mode, allowed in (("block", (0, 7)), ("mixed", range(8))):
            best = minimum(profiles_j, rows, allowed, n)
            count = count_plans(rows, allowed)[0]
            assert count == best["leaves"]+best["pruned"]
            if count <= 5000:
                exhaustive = minimum(profiles_j, rows, allowed, n, False)
                assert exhaustive["cost"] == best["cost"] and exhaustive["leaves"] == count
            plan = best["plan"]
            program, visits = synthesize(group, rows, plan, allowed)
            result = verify(group, rows, plan, allowed, program)
            assert sum(a for a, _ in result["totals"]) == best["cost"]
            gains = [round(100*(a-b)/a, 3) for a, b in result["totals"]]
            print(key, mode, "fixed", count, best["nodes"], best["leaves"], plan,
                  result["changed"], result["strict"], result["immediate_upper"],
                  min(gains), max(gains), flush=True)
            out[key+"_"+mode] = dict(fixed=best, visits=visits, program=program, **result)
    return dict(profiles=list(all_games), results=out)


if __name__ == "__main__":
    text = json.dumps(run(), indent=2)+"\n"
    if len(sys.argv) > 1:
        assert Path(sys.argv[1]).read_text() == text
    else:
        Path("cheapest.json").write_text(text)
