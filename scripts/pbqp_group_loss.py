"""Audit filter groups and unknown channel weights on fixed input graphs.

Each layer is a separate 64-dimensional loss vector. The denominator
is always the sum of the same channels' exact rounded total losses.
No claim concerns mixing channels before taking the squared norm.
"""

from fractions import Fraction
from itertools import combinations, product
import json
from pathlib import Path


ROOT = Path("reports/statistics/2026-12-28-pbqp-export/tolerance")


def minimum_edits(margins, losses, cap):
    """Smallest number of exact row replacements when 1 <= weights <= cap."""
    def contribution(m):
        return max(m, cap*m)

    excess = sum(map(contribution, margins))
    savings = sorted((contribution(m)+b for m, b in zip(margins, losses, strict=True)),
                     reverse=True)
    for count, value in enumerate(savings):
        if excess <= 0:
            return count
        excess -= value
    assert excess <= 0
    return len(savings)


def grouped(margins):
    """Largest cardinality of a violating subset, zero when none exists."""
    running = last = 0
    for k, margin in enumerate(sorted(margins, reverse=True), start=1):
        running += margin
        if running > 0:
            last = k
    return last


def exhaustive():
    for gaps in product((0, 1, 3), repeat=4):
        losses = [2, 5, 3, 7]
        z = [2*g-b for g, b in zip(gaps, losses, strict=True)]
        worst = max(len(s) if sum(s) > 0 else 0
                    for k in range(5) for s in combinations(z, k))
        assert worst == grouped(z)
        for h in (1, 2, 10):
            def ok(fixed):
                v = [-b if j in fixed else m for j, (m, b) in enumerate(zip(z, losses))]
                return all(sum(a*w for a, w in zip(v, weights)) <= 0
                           for weights in product((1, h), repeat=4))

            truth = min(k for k in range(5) if any(ok(s) for s in combinations(range(4), k)))
            assert truth == minimum_edits(z, losses, h)


def summary(path, mode):
    layers = json.loads(path.read_bytes())["layers"]
    groups = []
    ratios = []
    affected = 0
    failures = 0
    caps = (1, 4, 16, 64)
    edits = {h: 0 for h in caps}
    worst = Fraction()
    for row in layers:
        losses = [d+c for d, c in zip(row["offset"], row["optimum"], strict=True)]
        if mode == "pair":
            gaps = [p-c for p, c in zip(row["pair"], row["optimum"], strict=True)]
        else:
            gaps = row["tests"][mode]["loss"]
        assert min(losses) > 0 and min(gaps) >= 0
        worst = max(worst, Fraction(sum(gaps), sum(losses)))
        margins = [100*g-b for g, b in zip(gaps, losses, strict=True)]
        groups.append(grouped(margins))
        failures += sum(m > 0 for m in margins)
        plus = sum(max(m, 0) for m in margins)
        minus = sum(max(-m, 0) for m in margins)
        if plus:
            ratios.append(Fraction(minus, plus))
            affected += 1
        for h in caps:
            edits[h] += minimum_edits(margins, losses, h)
    if mode == "r100":
        assert not any(groups)
    print(path.parent.name, path.stem, mode, "failed layers", affected, "rows", failures,
          "largest group", max(groups), "peak layer ppm", round(1e6*worst, 2),
          "min cap", round(float(min(ratios)), 3) if ratios else "infinite",
          "edits", *(edits[h] for h in caps))


if __name__ == "__main__":
    exhaustive()
    for model in ("taesd3", "taef1"):
        for i in range(2):
            for method in ("pair", "r100"):
                summary(ROOT/model/f"fit-{i}.json", method)
