"""Audit sparse precision calendars without the two-suffix construction."""

from itertools import product
import json
from pathlib import Path
import random
import sys

from layout_advance import analyze, datasets
from layout_cuts import cut_costs


def verify_deadlines(game, published):
    """Propagate intervals conditional on visible flags. Test strict reversals."""
    layers, end, start = game
    n = len(layers)
    alphabet = range(len(layers[0][0]))
    prefixes = {(0, None) if start == 0 else (None, 0)}
    for cut in range(1, n):
        current = set()
        for prior, m in product(prefixes, alphabet):
            out = [None, None]
            for p, prev in enumerate(prior):
                if prev is None:
                    continue
                for c, f, _ in layers[cut-1][p][m]:
                    if out[f] is None or prev+c < out[f]:
                        out[f] = prev+c
            floor = min(x for x in out if x is not None)
            current.add(tuple(None if x is None else x-floor for x in out))
        prefixes = current
        intervals = {(end[1]-end[0],)*2}
        for j in reversed(range(cut, n)):
            bits = sum(1 << bit for (block, bit), t in published.items()
                       if block == j+1 and t <= cut)
            earlier = set()
            for ends in intervals:
                groups = {}
                for m, v in product(alphabet, ends):
                    prices = [min(c+v*f for c, f, _ in row[m]) for row in layers[j]]
                    groups.setdefault(m & bits, []).append(prices[1]-prices[0])
                for group in groups.values():
                    earlier.add((min(group), max(group)))
            intervals = earlier
        for (u, v), (lo, hi) in product(prefixes, intervals):
            if None not in (u, v) and lo < u-v < hi:
                return False
    return True


def verify_result(games, item):
    published = {(j, bit): when for j, bit, when in item["deadlines"]}
    width = item["width"]
    n = item["n"]
    assert len(published) == len(item["deadlines"])
    assert all(1 <= t < j <= n and 0 <= b < width for (j, b), t in published.items())
    assert all(verify_deadlines(game, published) for game in games.values())
    lead = sum(j-t for (j, _), t in published.items())
    peak = max(sum(t <= i < j for (j, _), t in published.items()) for i in range(1, n+1))
    assert lead == item["lead"] and peak == item["peak"]
    h = max((j-t for (j, _), t in published.items()), default=0)
    assert h == item["h"] and item["uniform"] == width*h*(2*n-h-1)//2
    needs = {}
    alternatives = [{}]
    for claim in item["witnesses"]:
        cut = claim["cut"]
        a, b = claim["words"]
        assert a[:cut] == b[:cut] and len(a) == len(b) == n
        for word, exit_id in [(a, 1), (b, 0)]:
            p = cut_costs(*games[claim["source"]], word, cut)
            assert p[exit_id] < p[1-exit_id]
        changed = [(j+1, k) for j in range(n) for k in range(width)
                   if (a[j]^b[j]) >> k & 1]
        assert claim["bits"] == [(j-1)*width+k for j, k in changed]
        if len(changed) == 1:
            needs[changed[0]] = min(cut, needs.get(changed[0], n))
        # Price every way to separate the explicit pairs. Any feasible
        # calendar must be at least as early as one of these assignments.
        alternatives = [old | {key: min(old.get(key, n), cut)}
                        for old in alternatives for key in changed]
    optimum = min((sum(j-t for (j, _), t in p.items()), len(p)) for p in alternatives)
    assert optimum == (lead, len(published))
    return published == needs


def small_tests():
    rng = random.Random(73824)
    seen_ties = 0
    for _ in range(120):
        n = rng.randrange(2, 6)
        layers = [[[[(rng.randrange(4), f, f) for f in (0, 1)]
                    for _ in range(2)] for _ in range(2)] for _ in range(n)]
        game = layers, (rng.randrange(2), rng.randrange(2)), 0
        result = analyze({"test": game})
        seen_ties += not verify_result({"test": game}, json.loads(json.dumps(result)))
        # Every complete path is legal here. Obtain all optimal exits
        # directly and test each possible release calendar.
        exits = {}
        for w in product(range(2), repeat=n):
            paths = {}
            for x in product(range(2), repeat=n):
                cost = sum(layers[k][(0, *x)[k]][w[k]][f][0] for k, f in enumerate(x))
                paths[x] = cost + game[1][x[-1]]
            best = min(paths.values())
            exits[w] = [x for x in paths if paths[x] == best]
        best = n*n
        for times in product(*(range(j+1) for j in range(n))):
            def works(rows, i):
                if i == n:
                    return True
                groups = {}
                for w, feasible in rows.items():
                    key = tuple(w[j] for j, t in enumerate(times) if t <= i)
                    groups.setdefault(key, {})[w] = feasible
                for group in groups.values():
                    for action in (0, 1):
                        keep = {w: [x for x in xs if x[i] == action] for w, xs in group.items()}
                        if all(keep.values()) and works(keep, i+1):
                            break
                    else:
                        return False
                return True
            if works(exits, 0):
                best = min(best, sum(j-t for j, t in enumerate(times)))
        assert best == result["lead"]
    print("Direct games", 120, "needing non-singleton constraints", seen_ties)


if __name__ == "__main__":
    data = json.loads(Path(sys.argv[1]).read_text())
    for name, profiles in datasets():
        print(name, "singletons sufficient", verify_result(profiles, data[name]))
    small_tests()
