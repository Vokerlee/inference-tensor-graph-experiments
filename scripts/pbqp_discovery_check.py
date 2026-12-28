"""Audit limited-search records and separate discovery from proof work."""

from pathlib import Path
import json
from statistics import median
import sys


HERE = Path("reports/statistics/2026-12-28-pbqp-export/discovery")
LIMITS = (256, 1024, 4096, 16384, 50000000)
METHODS = ("ordered", "plain")
TIMED = ("pair", "exact", "ordered", "plain", "ordered_full", "plain_full")


def check_limit(layers, method, quota):
    full = str(LIMITS[-1])
    totals = [0]*8
    for layer in layers:
        group = layer["tests"][method]
        v = group[str(quota)]
        for row in range(64):
            upper = v["gap"][row]
            uncertainty = v["uncertainty"][row]
            nodes = v["nodes"][row]
            found = v["found"][row]
            strict = layer["pair"][row]-layer["optimum"][row]
            done = group[full]["nodes"][row]
            last = group[full]["found"][row]
            assert 0 <= upper <= strict and upper <= uncertainty
            assert 0 <= found <= nodes == min(done, quota)
            assert (strict == 0) == (last == 0)
            assert (found == 0) == (upper == strict)
            assert (last <= quota) == (upper == 0)
            assert nodes == quota or uncertainty == 0
            values = [strict > 0, strict, upper > 0, upper,
                      uncertainty == 0, nodes, done, last]
            for i, count in enumerate(values):
                totals[i] += count
    base, cost, misses, gap, proofs, work, total, discover = totals
    print(method, quota, "miss", misses, "proofs", proofs, "recovered",
          round(1-gap/cost, 5), "work", round(work/total, 5))
    if quota == LIMITS[-1]:
        assert proofs == 2112 and not misses
        print("initial", base, cost, "work to reach best / proof", discover, total)


def check(name, path):
    data = json.loads(path.read_bytes())
    layers = data["layers"]
    assert data["name"] == name and len(layers) == 33 and len(set(data["images"])) == 8
    print(name, path.name)
    for layer in layers:
        assert len(layer["timings"]) == 12
        assert all(set(row) == set(TIMED) and min(row.values()) > 0 for row in layer["timings"])
        for method in METHODS:
            group = layer["tests"][method]
            for field in ("gap", "uncertainty"):
                curve = [group[str(n)][field] for n in LIMITS]
                assert all(len(values) == 64 for values in curve)
                for seq in zip(*curve, strict=True):
                    assert list(seq) == sorted(seq, reverse=True)
    for method in METHODS:
        for n in LIMITS:
            check_limit(layers, method, n)
    times = {key: [sum(layer["timings"][t][key] for layer in layers)
                   for t in range(12)] for key in TIMED}
    for key in TIMED:
        ratios = [a/b for a, b in zip(times["exact"], times[key], strict=True)]
        print(key, "ms", round(median(times[key])/1e6, 2), "reference over stage",
              *(round(f(ratios), 4) for f in (min, median, max)))
    return data["images"]


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE
    for name in ("taesd3", "taef1"):
        first, second = (check(name, root/name/f"fit-{i}.json") for i in range(2))
        assert not set(first).intersection(second)
