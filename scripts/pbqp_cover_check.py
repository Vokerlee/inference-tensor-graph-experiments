"""Audit portfolio feasibility and lower witnesses directly from graph counts."""

from fractions import Fraction
from functools import cache
import json
from pathlib import Path
import sys


@cache
def possible(groups, slots):
    """Can slots distinct orders meet every listed group? Branch on a column."""
    if not groups:
        return True
    if not slots or not all(groups):
        return False
    # Pairwise-disjoint groups require distinct orders.
    occupied = set()
    required = 0
    for group in sorted(groups, key=len):
        if occupied.isdisjoint(group):
            required += 1
            occupied.update(group)
    if required > slots:
        return False
    column = min(min(groups, key=lambda x: (len(x), x)))
    include = tuple(g for g in groups if column not in g)
    exclude = tuple(tuple(a for a in g if a != column) for g in groups)
    return possible(include, slots-1) or possible(exclude, slots)


def check(record, data, protected, other):
    def counts(g):
        layer, channel = divmod(g, 64)
        return [r[channel] for r in record["current"][layer]["counts"]]

    volume = [x for layer in record["current"] for x in layer["volume"]]
    assert len(record["current"]) == 33 and len(record["library"]) == 32
    assert len(set(map(tuple, record["library"]))) == 32
    for category in ("slots", "factors"):
        for key, row in data[category].items():
            chosen = row["portfolio"]
            assert chosen == sorted(set(chosen)) and all(0 <= j < 32 for j in chosen)
            spent, ratios = [], []
            for g in range(2112):
                prices = counts(g)
                t = min([prices[j] for j in chosen]+([volume[g]] if protected else []))
                spent.append(t)
                ratios.append(Fraction(t, min(prices)))
            assert max(ratios) == ratios[row["at"]] == Fraction(row["worst"])
            assert sum(spent) == row["total"] and sum(t > 2 for t in ratios) == row["above_two"]
            if category == "slots":
                limit = int(key)
                assert len(chosen) <= limit
            else:
                limit = len(chosen)-1
                assert max(ratios) <= int(key)
            groups = []
            max_ratio = max(ratios)
            for g in row["contrary"]:
                assert 0 <= g < 2112
                values = counts(g)
                best = min(values)

                def eligible(t):
                    if category == "slots":
                        return Fraction(t, best) < max_ratio
                    return t <= best*int(key)

                assert not protected or not eligible(volume[g])
                groups.append(tuple(i for i, t in enumerate(values) if eligible(t)))
            assert not possible(tuple(groups), limit)
            possible.cache_clear()
            if key == "2" and category == "factors":
                print("orders within twice the best", groups)
    fixed = data["slots"]["3" if protected else "4"]["portfolio"]
    costs, ratios = [], []
    for layer in other["current"]:
        for g, v in enumerate(layer["volume"]):
            line = [r[g] for r in layer["counts"]]
            t = min([line[j] for j in fixed]+([v] if protected else []))
            costs.append(t)
            ratios.append(Fraction(t, min(line)))
    summary = data["transfer"]
    assert sum(costs) == summary["total"] and max(ratios) == Fraction(summary["worst"])
    assert sum(x > 2 for x in ratios) == summary["above_two"]


if __name__ == "__main__":
    root = Path("reports/statistics/2026-12-28-pbqp-geometry/races")
    report = json.loads(Path(sys.argv[1]).read_bytes())
    for name in ("taesd3", "taef1"):
        other = "taef1" if name == "taesd3" else "taesd3"
        for protected in (False, True):
            data = report[name+("-volume" if protected else "")]
            assert data["transfer"]["target"] == other
            check(json.loads((root/name/"races.json").read_bytes()), data, protected,
                  json.loads((root/other/"races.json").read_bytes()))
