"""Preserve the reference price if later approvals change with the tensor.

Identical masks must use identical deterministic kernels through their
common prefix, or the two controllers can diverge before the first change.
After the first change the counterfactual reference votes are unconstrained.
The reference only needs to be simulated at compilation time.
"""
from functools import cache
from itertools import product
import json
from pathlib import Path
import sys

from layout_branches import profiles
from layout_cheapest import minimum
from layout_dominance import synthesize
from layout_lookahead import offline
from layout_portable import common, greatest, labeled
from layout_price_guard import Prices, execute


def shared(old, new):
    """Include the block at which both see the last common approval."""
    return next(i+1 for i, (a, b) in enumerate(zip(old, new, strict=True)) if a != b)


def cheapest_reference(game, ref, plan):
    """Offline optimization over all independent future reference votes."""
    layers, end, start = game
    v = end
    for i in reversed(range(len(plan))):
        masks = (ref[i],) if i < len(ref) else (0, plan[i])
        v = tuple(min(c+v[f] for m in masks for c, f, _ in row[m]) for row in layers[i])
    return v[start]


def robust(games, rows, plan, allowed):
    @cache
    def cap(ref):
        return tuple(cheapest_reference(g, ref, plan) for g in games)

    def limit(new, ref):
        return cap(ref[:shared(ref, new)])

    result = synthesize(games, rows, plan, allowed, ceiling=limit)
    cap.cache_clear()
    return result


def compare(games, rows, plan, allowed, old, updated):
    """Price all reference suffixes independently by enumeration."""
    n = len(plan)

    @cache
    def price(word):
        return tuple(offline(*g, word)[0] for g in games)

    minima = {}
    for votes in product((0, 1), repeat=n):
        word = tuple(x*a for x, a in zip(plan, votes, strict=True))
        values = price(word)
        for k in range(1, n+1):
            prefix = word[:k]
            if prefix not in minima:
                minima[prefix] = values
            else:
                minima[prefix] = tuple(map(min, minima[prefix], values))
    for prefix, values in minima.items():
        assert values == tuple(cheapest_reference(g, prefix, plan) for g in games)

    changed = strict = exposed = upper = 0
    worst = 0
    profile_counts = [0]*len(games)
    first = [0]*n
    savings = [[0, 0] for _ in games]
    for votes in product((0, 1), repeat=n):
        ref = tuple(x*a for x, a in zip(plan, votes, strict=True))
        naive, word = execute(old, votes), execute(updated, votes)
        if naive != ref:
            limit = minima[ref[:shared(ref, naive)]]
            gap = max(a-b for a, b in zip(price(naive), limit, strict=True))
            exposed += gap > 0
            worst = max(worst, gap)

        # A first change must be legal and safe even if every later
        # vote in the replacement is a veto. Future reference votes
        # remain free. Ignore all other continuation tests for this bound.
        s = len(rows)-1
        possible = False
        for i, vote in enumerate(votes):
            if vote:
                limit = minima[ref[:i+1]]
                for m in allowed:
                    if plan[i] & ~m or m == plan[i] or rows[s][m] is None:
                        continue
                    candidate = ref[:i]+(m,)+(0,)*(n-i-1)
                    if all(a <= b for a, b in zip(price(candidate), limit, strict=True)):
                        possible = True
                        break
            s = rows[s][ref[i]]
        upper += possible
        s = len(rows)-1
        for i, m in enumerate(word):
            assert m in allowed and (votes[i] or m == 0) and not ref[i] & ~m
            s = rows[s][m]
            assert s is not None
        assert s == 0
        if word == ref:
            limit = price(ref)
        else:
            assert possible and naive != ref
            k = shared(ref, word)
            first[k-1] += 1
            changed += 1
            limit = minima[ref[:k]]
        for j, (a, b, d) in enumerate(zip(price(word), limit, price(ref), strict=True)):
            assert a <= b <= d
            profile_counts[j] += a < b
            savings[j][0] += d
            savings[j][1] += a
        strict += all(a < b for a, b in zip(price(word), limit, strict=True))
    price.cache_clear()
    return dict(changed=changed, strict=strict, upper=upper, previous_exposed=exposed,
                worst_previous=worst, first=first, strict_by_profile=profile_counts,
                identical_vote_totals=savings)


def run():
    base, extra = profiles()
    all_games = {**base, **extra, **labeled()}
    games = list(all_games.values())
    tables = [greatest(g)[0] for g in games]
    result = {}
    for key, group, menus in (("primary", games[-2:], tables[-2:]), ("full", games, tables)):
        rows = common(menus)
        local = [Prices(g, t, (0,)*12) for g, t in zip(group, menus, strict=True)]
        for mode, allowed in (("block", (0, 7)), ("mixed", range(8))):
            plan = minimum(local, rows, allowed, 12)["plan"]
            old, _ = synthesize(group, rows, plan, allowed)
            program, visits = robust(group, rows, plan, allowed)
            values = compare(group, rows, plan, allowed, old, program)
            print(key, mode, "live", *(values[k] for k in ("changed", "strict", "upper",
                  "previous_exposed", "worst_previous", "first")), "states", visits, len(program))
            result[key+"_"+mode] = dict(plan=plan, program=program, visits=visits, **values)
    return dict(profiles=list(all_games), results=result)


if __name__ == "__main__":
    text = json.dumps(run(), indent=2)+"\n"
    if len(sys.argv) > 1:
        assert Path(sys.argv[1]).read_text() == text
    else:
        Path("reactive.json").write_text(text)
