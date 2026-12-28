"""Audit converged beam gaps and the measured cost of one batch of layers."""

from itertools import product
import json
from pathlib import Path
from statistics import median


ROOT = Path("reports/statistics/2026-12-28-pbqp-geometry/races")
WIDTHS = ("1", "4", "16", "64", "256")
METHODS = ("physical", "volume", "multi", "reordered")


def obstruction():
    # Independent evaluation of the quadratic example from the paper.
    for n in range(7, 15):
        r = (n-5)//2
        inside, edge = [], []
        for x in product((0, 1), repeat=n):
            j = n-sum(x)
            pairs = sum((x[u]-x[v])**2 for u in range(n) for v in range(u+1, n)
                        if (u, v) != (0, 1))
            cost = sum(x)+(x[0]+x[1])**2+2*pairs
            delta = {(0, 0): 0, (0, 1): -1, (1, 0): -1, (1, 1): 4}
            assert cost == n-j+2*j*(n-j)+delta[x[:2]]
            assert (cost == 0) == (j == n)
            if j <= r:
                inside.append(cost)
            if j == r+1:
                edge.append(cost)
        assert max(inside) < min(edge)


def gaps(data):
    assert all(0 <= int(k) < 64 and int(v) > 0 for k, v in data.items())
    return [data.get(str(i), 0) for i in range(64)]


def check(name):
    record = json.loads((ROOT/"beams"/name/"beam.json").read_bytes())
    original = json.loads((ROOT/name/"races.json").read_bytes())["source"]["current"]
    assert record["name"] == name and record["images"] == original["images"]
    same = record["tables"] == original["tables"]
    rows = record["layers"]
    assert len(rows) == 33
    joint = []
    seeds = []
    for layer in rows:
        seed = gaps(layer["multi"]["seed"])
        assert seed == gaps(layer["reordered"]["seed"])
        seeds.extend(seed)
        start = [a-b for a, b in zip(layer["initial"], layer["optimum"], strict=True)]
        assert len(start) == 64 and all(0 <= s <= t for s, t in zip(seed, start))
        for mode, width in product(METHODS, WIDTHS):
            trace = layer[mode][width]
            assert len(trace["sweeps"]) == 64 and all(1 <= i <= 64 for i in trace["sweeps"])
            earlier = seed if mode in ("multi", "reordered") else start
            for when in ("first", "final"):
                later = gaps(trace[when])
                assert all(x <= y for x, y in zip(later, earlier))
                earlier = later
        times = layer["timings"]
        assert len(times) == 12
        for t in times:
            assert set(t) == {"0", "4", "16", "64"} and min(t.values()) > 0
    print(name, "same tables as schedules", same, "pair misses", sum(x>0 for x in seeds))
    for mode, width in product(METHODS, WIDTHS):
        cases = [v for layer in rows for v in gaps(layer[mode][width]["final"])]
        joint.append(cases)
        misses = sum(x > 0 for x in cases)
        share = sum(cases)/sum(seeds)
        print(mode, width, misses, f"{100*share:.3f}%")
    print("best among all controls, misses", sum(min(g)>0 for g in zip(*joint)))
    print("best among all controls, gap", sum(map(min, zip(*joint)))/sum(seeds))

    def totals(width):
        return [sum(layer["timings"][r][width] for layer in rows) for r in range(12)]

    exact = totals("0")
    for width in ("0", "4", "16", "64"):
        trial = totals(width)
        ratios = [v/e for v, e in zip(trial, exact)]
        print(name, width, "ms", median(trial)/1e6,
              "ratio", median(ratios), min(ratios), max(ratios))


if __name__ == "__main__":
    obstruction()
    for model in ("taesd3", "taef1"):
        check(model)
