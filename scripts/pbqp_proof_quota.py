"""Spend exactly k proofs per layer on the frozen pair-descent graphs.

Primary test: k=16, ranking by small gap between the two best runs
relative to spread. Other scores and quotas are controls. No parameter
is fitted and the exact values are used only for evaluation.
"""

from fractions import Fraction
from itertools import product
import json
from math import comb
from pathlib import Path
import sys


HERE = Path("reports/statistics/2026-12-28-pbqp-export/consensus")
QUOTAS = (1, 4, 8, 16, 32, 48, 64)
RULES = ("relative", "margin", "progress", "spread", "physical", "oracle")


def verify_examples():
    """Alias all observable costs on constant starts for two squared losses."""
    for n in range(4, 7):
        def g(j, hidden):
            return n-j+2*j*(n-j) if hidden else n+(n-2)*j+j*(n-j)

        def value(x, hidden):
            j = sum(i == a for i, a in enumerate(x))
            bad = sum(a not in (i, (i+1) % n) for i, a in enumerate(x))
            return g(j, hidden)+bad

        fallback = tuple((i+1) % n for i in range(n))
        for hidden in (False, True):
            assert value(fallback, hidden) == n
            for x in product(range(n), repeat=n):
                cost = value(x, hidden)
                if x != fallback:
                    assert (cost < n) == (hidden and x == tuple(range(n)))
                if len(set(x)) == 1:
                    assert cost == 4*n-5
            for j in (0, 1):
                assert g(j+1, hidden) > g(j, hidden)


def scores(starts, intact, gap):
    costs = sorted(starts)
    assert len(costs) == 9 and costs[0] <= intact and gap >= 0
    margin = costs[1]-costs[0]
    spread = costs[-1]-costs[0]
    return (Fraction(margin, max(1, spread)), margin, costs[0]-intact,
            -spread, 0, -gap)


def unseen_tail(histogram, k, observed):
    """Exact random-selection tail for a fixed quota in every layer."""
    dist = [1]
    denom = comb(64, k)
    for misses in histogram:
        other = [0]*(len(dist)+min(k, misses))
        for count in range(max(0, k+misses-64), min(k, misses)+1):
            ways = comb(misses, count)*comb(64-misses, k-count)
            for i, number in enumerate(dist):
                other[i+count] += number*ways
        dist = other
    assert sum(dist) == denom**len(histogram)
    return sum(dist[observed:])/sum(dist)


def profile(path):
    data = json.loads(path.read_bytes())
    totals = {r: {k: [0]*3 for k in QUOTAS} for r in RULES}
    histogram = []
    for layer in data["layers"]:
        gaps = [min(x)-y for x, y in zip(layer["fits"], layer["optimal"], strict=True)]
        priorities = [scores(x, c, g) for x, c, g in
                      zip(layer["fits"], layer["intact"], gaps, strict=True)]
        histogram.append(sum(g > 0 for g in gaps))
        assert len(gaps) == 64
        for j, r in enumerate(RULES):
            order = sorted(range(64), key=lambda i: priorities[i][j])
            for k in QUOTAS:
                counts = totals[r][k]
                for i in order[:k]:
                    counts[0] += gaps[i] > 0
                    counts[1] += gaps[i]
                    counts[2] += layer["expansions"][i]
    assert len(histogram) == 33
    full = totals["oracle"][64]
    print(data["name"], path.name, "full", full)
    for r in RULES:
        assert totals[r][64] == full
        t = totals[r][16]
        assert all(totals[r][k][1] <= totals["oracle"][k][1] for k in QUOTAS)
        print(r, t[0], *(round(a/b, 4) for a, b in zip(t, full, strict=True)),
              "random tail", format(unseen_tail(histogram, 16, t[0]), ".5g"),
              "gain curve", *(round(totals[r][k][1]/full[1], 4) for k in QUOTAS))


if __name__ == "__main__":
    verify_examples()
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE
    for model, fit in product(("taesd3", "taef1"), range(2)):
        profile(root/model/f"fit-{fit}.json")
