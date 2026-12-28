"""Recompute the cost of accepting unanimous nine-start local fits."""

from collections import Counter
from fractions import Fraction
import json
from pathlib import Path
from statistics import median
import sys


HERE = Path("reports/statistics/2026-12-28-pbqp-export/consensus")
METHODS = ("pairs", "selective", "exact")


def report(path):
    data = json.loads(path.read_bytes())
    totals = Counter()
    histogram = Counter()
    random_misses, random_gap = 0, 0
    elapsed = {key: [0]*12 for key in METHODS}
    assert len(data["layers"]) == 33 and len(set(data["images"])) == 8
    for layer in data["layers"]:
        for key in ("fits", "identical", "intact", "optimal", "expansions"):
            assert len(layer[key]) == 64
        disputed, base_misses, base_gap = 0, 0, 0
        for row in range(64):
            starts = layer["fits"][row]
            assert len(starts) == 9
            best, opt = min(starts), layer["optimal"][row]
            count = starts.count(best)
            assert opt <= best <= layer["intact"][row]
            gap = best-opt
            miss = int(gap > 0)
            nodes = layer["expansions"][row]
            assert nodes >= 1
            base_misses += miss
            base_gap += gap
            disputed += count < 9
            histogram[count] += 1
            totals["full_nodes"] += nodes
            totals["all_misses"] += miss
            totals["all_gap"] += gap
            if count == 9:
                totals["bypass"] += 1
                totals["bypass_nodes"] += nodes
                totals["remaining_misses"] += miss
                totals["remaining_gap"] += gap
            if layer["identical"][row]:
                assert count == 9
                totals["identical"] += 1
                totals["identical_misses"] += miss
                totals["identical_gap"] += gap
        # Exact expectation without independence between graph costs.
        random_misses += Fraction((64-disputed)*base_misses, 64)
        random_gap += Fraction((64-disputed)*base_gap, 64)
        assert len(layer["timings"]) == 12
        for k, times in enumerate(layer["timings"]):
            assert set(times) == set(METHODS)
            for key, value in times.items():
                assert value > 0
                elapsed[key][k] += value
    ratios = [a/b for a, b in zip(elapsed["selective"], elapsed["exact"], strict=True)]
    print(data["name"], path.name, "counts", dict(totals))
    print("multiplicity", sorted(histogram.items()), "random missed", float(random_misses),
          "gap", float(random_gap))
    print("median ms", {k: round(median(v)/1e6, 2) for k, v in elapsed.items()},
          "selective/exact", *(round(f(ratios), 4) for f in (min, median, max)))
    return data["images"]


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE
    for model in ("taesd3", "taef1"):
        train, other = (report(root/model/f"fit-{i}.json") for i in range(2))
        assert not set(train).intersection(other)
