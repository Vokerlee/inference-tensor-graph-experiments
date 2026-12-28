"""Independently verify the ResMLP lower certificates for all mixture weights.

Enumerate complete nondominated route prices by working backwards
directly from the two raw profiles. No game states or policy tables.
"""

from fractions import Fraction
from itertools import product
import json
from pathlib import Path


ROOT = Path("reports/statistics/2026-12-28-layout-dispatch")
REPLAY = ROOT.parent/"2026-12-28-layout-lookahead"/"replay"


def prices(records, word, common_kernel):
    options = list(product(range(3), repeat=3))
    suffix = [[(0, 0)], [tuple(row["final_ns"] for row in records)]]
    for i in reversed(range(len(word))):
        next_costs = []
        for p in (0, 1):
            pairs = set()
            for f in (0, 1):
                edges = []
                for k, layout in enumerate(options):
                    token = sum(1 << j for j, v in enumerate(layout) if v == 2)
                    if token != word[i] or (layout[-1] == 1) != f:
                        continue
                    copy = int(p != int(layout[0] != 0))
                    edges.append(tuple(rec["rows"][i]["cost"][k] +
                                       copy*rec["rows"][i]["transpose"][p] for rec in records))
                if not common_kernel and edges:
                    edges = [tuple(map(min, zip(*edges)))]
                for x, y in edges:
                    pairs.update((x+a, y+b) for a, b in suffix[f])
            retained = []
            for x, y in sorted(pairs):
                if not retained or retained[-1][1] > y:
                    retained.append((x, y))
            next_costs.append(retained)
        suffix = next_costs
    a, b = map(min, zip(*suffix[0]))
    return [(x-a, y-b) for x, y in suffix[0]]


def check(points, budget):
    # At every weight w, regret of the scalar planner is the smallest
    # max-coordinate among all pairs tied for the cheapest linear price.
    # An optimum can change only where two lines meet. At a breakpoint
    # favorable ties can only improve on either adjacent open interval.
    def mix(t, point):
        return t*point[0]+(1-t)*point[1]

    def winning(t):
        value = min(mix(t, p) for p in points)
        return min(max(p) for p in points if mix(t, p) == value)

    levels = {Fraction(0), Fraction(1)}
    for x, y in points:
        for u, v in points:
            if x < u:
                levels.add(Fraction(y-v, (u-x)+(y-v)))
    ordered = sorted(levels)
    costs = [winning(t) for t in ordered]
    allowed = [t for t, c in zip(ordered, costs, strict=True) if c <= budget]
    if allowed:
        lo, hi = min(allowed), max(allowed)
        for t in ordered+[(a+b)/2 for a, b in zip(ordered, ordered[1:])]:
            assert (lo <= t <= hi) == (winning(t) <= budget)
        return min(costs), [str(lo), str(hi)]
    return min(costs), None


def main():
    report = json.loads((ROOT/"mixtures"/"mixtures.json").read_bytes())
    hidden = json.loads((ROOT/"hidden"/"hidden.json").read_bytes())
    assert len(report["profiles"]) == 8
    for name, row in report["profiles"].items():
        value = row["lower"]
        assert row["full"] == hidden["profiles"][name]["full_lower"]
        assert row["full"] <= value == row["upper"] == row["policy"]["cost"]
        assert value <= row["half"][-1]["cost"]
        if not name.startswith("axis"):
            assert value == row["full"]
            continue
        _, workers, kind = name.split("-")
        records = [json.loads((REPLAY/f"axis-{workers}-{k}.json").read_bytes()) for k in (0, 1)]
        lower, upper = Fraction(0), Fraction(1)
        for witness in row["proof"]:
            points = prices(records, witness["word"], kind == "kernel")
            cost, interval = check(points, value-1)
            assert witness["attainable"] == min(map(max, points))
            assert witness["best_supported"] == cost and witness["span"] == interval
            print(name, "excess pairs", points, "allowed below", value, interval)
            if interval is None:
                lower, upper = Fraction(1), Fraction(0)
            else:
                lower = max(lower, Fraction(interval[0]))
                upper = min(upper, Fraction(interval[1]))
        assert lower > upper


if __name__ == "__main__":
    main()
