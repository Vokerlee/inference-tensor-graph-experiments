"""Compute exact two-layout queue sizes without enumerating preview windows.

Each key is a normalized offline prefix price, the number of uncommitted
outputs and the largest such count so far. The physical requests are not
stored. The counter aggregates words, not observed traffic frequencies.
"""

from collections import Counter
from functools import lru_cache
from itertools import product
import json
from math import comb
from pathlib import Path
import random
import sys

from layout_cuts import extend, normalize
from layout_lookahead import extrema, step, transitions


def successor(table, prices, mask):
    """Report a permutation only for two distinct, uniquely optimal parents."""
    best = [None, None]
    parents = [set(), set()]
    for p, price in enumerate(prices):
        if price is None:
            continue
        for c, f, _ in table[p][mask]:
            value = price+c
            if best[f] is None or value < best[f]:
                best[f] = value
                parents[f] = {p}
            elif value == best[f]:
                parents[f].add(p)
    bijective = parents == [{0}, {1}] or parents == [{1}, {0}]
    return normalize(best), bijective


def pending(prices, limits, previous, bijective):
    """A strict reversal requires both destinations to be reachable."""
    if None not in prices and limits[0] < prices[0]-prices[1] < limits[1]:
        return previous+1 if bijective else 1
    return 0


def budget_bounds(layers, terminal, nominal, budget):
    """Suffix premiums indexed by remaining Hamming distance, including zero."""
    last = terminal[1]-terminal[0]
    bounds = [[(last, last)]*(budget+1)]
    for layer, initial in zip(reversed(layers), reversed(nominal), strict=True):
        row = []
        for b in range(budget+1):
            values = [step(layer, m, d) for m in range(len(layer[0]))
                      if (paid := (m ^ initial).bit_count()) <= b
                      for d in bounds[-1][b-paid]]
            row.append((min(values), max(values)))
        bounds.append(row)
    return bounds[::-1]


def count(layers, terminal, start, nominal=None, budget=0):
    """Count maximal delays and aggregate unresolved outputs after each read."""
    if nominal is None:
        bounds = [[interval] for interval in extrema(layers, terminal)]
    else:
        bounds = budget_bounds(layers, terminal, nominal, budget)
    initial = (None, 0) if start else (0, None)
    states = Counter({(initial, budget, 0, 0): 1})
    work, width = 0, 1
    pending_sums = []
    for i, table in enumerate(layers):
        @lru_cache(maxsize=None)
        def advance(prices, m):
            return successor(table, prices, m)

        following = Counter()
        for (prices, left, lag, peak), frequency in states.items():
            for m in range(len(table[0])):
                cost = 0 if nominal is None else (nominal[i] ^ m).bit_count()
                if cost > left:
                    continue
                work += 1
                pair, bijection = advance(prices, m)
                size = pending(pair, bounds[i+1][left-cost], lag, bijection)
                following[pair, left-cost, size, max(peak, size)] += frequency
        states = following
        width = max(width, len(states))
        # Prefix weights only. Full-word averages need suffix multiplicities.
        pending_sums.append(sum(key[2]*v for key, v in states.items()))
    peaks = Counter()
    for (_, _, lag, peak), frequency in states.items():
        assert lag == 0
        peaks[peak] += frequency
    return dict(peak=dict(sorted(peaks.items())), transitions=work, width=width,
                prefix_sums=pending_sums)


def exhaustive(layers, terminal, start, nominal=None, budget=0):
    """Small oracle. Intersect sets for every cut, reading time and completion."""
    initial = (None, 0) if start else (0, None)
    common = {}
    words = []
    for word in product(*(range(len(t[0])) for t in layers)):
        if nominal is not None and sum((a ^ b).bit_count() for a, b in
                                       zip(nominal, word, strict=True)) > budget:
            continue
        words.append(word)
        left = [initial]
        for table, m in zip(layers, word, strict=True):
            left.append(extend(table, left[-1], m))
        right = terminal
        for i in reversed(range(len(layers))):
            prices = [(c+right[f], f) for f, c in enumerate(left[i+1]) if c is not None]
            layouts = {f for c, f in prices if c == min(prices)[0]}
            for j in range(i+1, len(word)+1):
                common.setdefault((word[:j], i), {0, 1}).intersection_update(layouts)
            right = extend(layers[i], right, word[i], True)
    peaks = Counter()
    for word in words:
        read = 0
        peak = 0
        for i in range(len(word)):
            read = next(j for j in range(max(read, i+1), len(word)+1) if common[word[:j], i])
            peak = max(peak, read-i-1)
        peaks[peak] += 1
    sums = []
    for j in range(1, len(layers)+1):
        sums.append(sum(j-next((i for i in range(j) if not common[p, i]), j)
                        for p in {w[:j] for w in words}))
    return dict(peak=peaks, prefix_sums=sums)


def audit():
    rng = random.Random(3597)
    cases = 0
    for n in range(1, 8):
        for _ in range(25):
            def edges():
                destinations = rng.choice([(0,), (1,), (0, 1), (0, 0, 1), (0, 1, 1)])
                return tuple((rng.randrange(4), f, k) for k, f in enumerate(destinations))
            layers = [[[edges(), edges()] for _ in range(2)] for _ in range(n)]
            args = layers, (rng.randrange(4), rng.randrange(4)), rng.randrange(2)
            nominal = [rng.randrange(2) for _ in layers]
            for limits in ((), (nominal, rng.randrange(n+1))):
                oracle = exhaustive(*args, *limits)
                actual = count(*args, *limits)
                assert all(actual[key] == v for key, v in oracle.items())
                cases += 1
    return cases


def long_case(n):
    free = [[((0, 0, 0), (0, 1, 1))]*2 for _ in range(2)]
    carry = [[((0, p, p),)]*2 for p in range(2)]
    terminal = [[((p, 0, 0),), ((1-p, 0, 0),)] for p in range(2)]
    result = count([free]+[carry]*(n-2)+[terminal], (0, 0), 0)
    assert result["peak"] == {n-1: 2**n}
    assert result["width"] == 1 and result["transitions"] == 2*n
    del result["prefix_sums"]
    return result


def main(profiles):
    archive = Path("reports/statistics/2026-12-28-layout-dispatch")
    previous = json.loads((archive/"earliest.json").read_bytes())
    thresholds = json.loads((archive/"exceptions/exceptions.json").read_bytes())["profiles"]
    result = dict(oracle=audit(), stress=long_case(1024), profiles={})
    for path in sorted(profiles.glob("*.json")):
        capture = json.loads(path.read_bytes())
        name = path.stem.split("-")[0]
        args = transitions(name, capture["rows"], capture["final_ns"])[:3]
        row = count(*args)
        expected = previous[path.stem]
        assert row["peak"] == {int(k): v for k, v in expected["peak"].items()}
        alphabet = len(args[0][0][0])
        total_wait = sum(n*alphabet**i for i, n in enumerate(reversed(row["prefix_sums"])))
        assert total_wait == sum(int(k)*v for cut in expected["cuts"] for k, v in cut.items())
        row["budgets"] = {}
        for label in ("0", "100"):
            nominal = capture["words"][label]
            radii = [w["radius"] for w in thresholds[path.stem][label]]
            bits = len(nominal)*(alphabet.bit_length()-1)
            outcomes = row["budgets"][label] = {}
            for b in sorted({0, 1, *radii, *(r-1 for r in radii)}):
                test = count(*args, nominal, b)
                assert max(test["peak"]) == sum(b >= r for r in radii)
                assert sum(test["peak"].values()) == sum(comb(bits, k) for k in range(b+1))
                outcomes[b] = test["peak"]
        print(path.stem, row["width"], row["transitions"], row["budgets"], flush=True)
        result["profiles"][path.stem] = row
    assert len(result["profiles"]) == 8
    Path("backlog.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
