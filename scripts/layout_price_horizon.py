"""Separate future price information from future precision requests.

For each prefix, determine how far the runtime has to know transition
tables to issue exactly as early as with the entire profile. Beyond
the last known table it must preserve the option to finish optimally
at either reachable endpoint. Known requests always stop at the prefix.
"""

from collections import Counter
from functools import cache
from itertools import product
import json
from math import prod
from pathlib import Path
import random

from layout_advance import datasets
from layout_backlog import pending, successor
from layout_lookahead import extrema, step


def premium_ranges(layers, terminal):
    """limits[j][k] assumes k unseen tables after the first j requests."""
    width = abs(terminal[1] - terminal[0]) + 1
    for table in layers:
        costs = [c for row in table for edges in row for c, _, _ in edges]
        width += max(costs) - min(costs)
    # This penalty forces any specified reachable final layout. It exceeds
    # every difference between two route costs through any prefix.
    delta = terminal[1] - terminal[0]
    limits = [[(delta, delta)]]
    for table in reversed(layers):
        intervals = [(-width, width)]
        for endpoints in limits[-1]:
            values = [step(table, m, d) for m in range(len(table[0])) for d in endpoints]
            intervals.append((min(values), max(values)))
        limits.append(intervals)
    limits.reverse()
    assert [row[-1] for row in limits] == list(extrema(layers, terminal))
    return limits


def summarize(peak, waiting, histogram):
    return dict(peak=peak, waiting=waiting, required=dict(sorted(histogram.items())))


def measure(layers, terminal, start):
    """One pass over prefix classes for every depth and every request word."""
    n = len(layers)
    limits = premium_ranges(layers, terminal)
    peak, waiting = [0] * n, [0] * n
    initial = (None, 0) if start else (0, None)
    # Consecutive distinct parents give the entire queue if a split exists.
    states = Counter({(initial, 0, 0): 1})
    for j, table in enumerate(layers, start=1):
        @cache
        def advance(prices, m):
            return successor(table, prices, m)

        following = Counter()
        suffixes = prod(len(layer[0]) for layer in layers[j:])
        for (prices, run, depth), freq in states.items():
            for m in range(len(table[0])):
                pair, bijective = advance(prices, m)
                length = run + 1 if bijective else 1
                delays = [pending(pair, interval, run, bijective) for interval in limits[j]]
                assert delays == sorted(delays, reverse=True)
                assert set(delays) <= {0, length}
                need = delays.index(delays[-1])
                following[pair, length, max(depth, need)] += freq
                for k in range(n):
                    backlog = delays[min(k, len(delays)-1)]
                    peak[k] = max(peak[k], backlog)
                    waiting[k] += backlog * freq * suffixes
        states = following

    histogram = Counter()
    for (_, _, d), freq in states.items():
        histogram[d] += freq
    assert sum(histogram.values()) == prod(len(layer[0]) for layer in layers)
    assert max(histogram) == waiting.index(waiting[-1])
    return summarize(peak, waiting, histogram)


def oracle(layers, terminal, start):
    """Enumerate all paths, preserving ties for each required destination."""
    n = len(layers)
    peak, waiting = [0] * n, [0] * n
    histogram = Counter()
    words = list(product(*(range(len(t[0])) for t in layers)))
    common = {}
    for word in words:
        paths = {(start,): 0}
        for end, (m, table) in enumerate(zip(word, layers, strict=True), start=1):
            extended = {}
            for route, total in paths.items():
                for cost, f, _ in table[route[-1]][m]:
                    key = route + (f,)
                    extended[key] = min(extended.get(key, total+cost), total+cost)
            paths = extended
            for final in ([None] if end == n else {r[-1] for r in paths}):
                candidates = {r: v + (terminal[r[-1]] if final is None else 0)
                              for r, v in paths.items() if final is None or r[-1] == final}
                best = min(candidates.values())
                winners = [r for r, v in candidates.items() if v == best]
                for j in range(1, end+1):
                    for i in range(1, j+1):
                        common.setdefault((word[:j], end, i), {0, 1}).intersection_update(
                            r[i] for r in winners)

    for word in words:
        need = 0
        for j in range(1, n+1):
            delays = []
            for k in range(n):
                end = min(j+k, n)
                delay = next((j-i+1 for i in range(1, j+1)
                              if not common[word[:j], end, i]), 0)
                delays.append(delay)
                peak[k] = max(peak[k], delay)
                waiting[k] += delay
            need = max(need, delays.index(delays[-1]))
        histogram[need] += 1
    return summarize(peak, waiting, histogram)


def audit():
    rng = random.Random(392987)
    cases = 0
    for n in range(1, 7):
        def edges():
            exits = rng.choice([(0,), (1,), (0, 1), (0, 0, 1), (0, 1, 1)])
            return tuple((rng.randrange(4), f, a) for a, f in enumerate(exits))

        for _ in range(20):
            layers = [[[edges(), edges()] for _ in range(2)] for _ in range(n)]
            args = layers, (rng.randrange(4), rng.randrange(4)), rng.randrange(2)
            assert oracle(*args) == measure(*args)
            cases += 1

    for n in range(2, 33):
        free = [[((0, 0, 0), (0, 1, 1))]*2 for _ in range(2)]
        carry = [[((0, p, p), (2, 1-p, 1-p))]*2 for p in range(2)]
        r = measure([free] + [carry]*(n-1), (0, 1), 0)
        assert r["peak"] == list(reversed(range(n)))
        assert r["required"] == {n-1: 2**n}
    return cases


def study():
    data = {}
    for name, group in datasets():
        if len(group) == 1:
            result = measure(*group[name])
            data[name] = result
            print(name, result["peak"], result["required"])
    assert len(data) == 32
    return {"enumerated_cases": audit(), "profiles": data}


if __name__ == "__main__":
    Path("horizon.json").write_text(json.dumps(study(), indent=2) + "\n")
