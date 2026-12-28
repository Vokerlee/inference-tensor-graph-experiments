"""Audit hidden-profile dispatch by enumerating complete layout routes.

Only the Python standard library is needed. No dependency on the game
recursion or kernel planner. Run from the repository root.
"""

from itertools import combinations, groupby, product
import json
from pathlib import Path


ROOT = Path("reports/statistics/2026-12-28-layout-dispatch")
REPLAY = ROOT.parent/"2026-12-28-layout-lookahead"/"replay"


def paths(record, word):
    """Minimum prices by layout path, enumerating all 27 block choices."""
    costs = {(): 0}
    for row, token in zip(record["rows"], word, strict=True):
        edges = {}
        for k, options in enumerate(product(range(3), repeat=3)):
            if sum(1 << i for i, a in enumerate(options) if a == 2) != token:
                continue
            for p in (0, 1):
                f = int(options[-1] == 1)
                cost = row["cost"][k]
                if p != int(options[0] != 0):
                    cost += row["transpose"][p]
                edges[p, f] = min(edges.get((p, f), cost), cost)
        costs = {prefix+(f,): price+c for prefix, price in costs.items()
                 for (p, f), c in edges.items() if p == (prefix[-1] if prefix else 0)}
    return {path: cost+path[-1]*record["final_ns"] for path, cost in costs.items()}


def allowed(records, word):
    left, right = (paths(record, word) for record in records)
    assert left.keys() == right.keys()
    a, b = min(left.values()), min(right.values())
    return {p: max(left[p]-a, right[p]-b) for p in left}


def joint(words, costs, h):
    """Group words by revealed prefixes and intersect feasible route prefixes."""
    def minimum(i, indexes):
        if i == len(words[0]):
            assert len(indexes) == 1
            return costs[indexes[0]]
        children = []
        for _, group in groupby(indexes, key=lambda j: words[j][:i+h+1]):
            choices = {}
            for prefix, value in minimum(i+1, list(group)).items():
                shorter = prefix[:-1]
                choices[shorter] = min(choices.get(shorter, value), value)
            children.append(choices)
        common = set.intersection(*(set(child) for child in children))
        return {p: max(child[p] for child in children) for p in common}

    assert list(words) == sorted(words)
    return minimum(0, list(range(len(words))))[()]


def main():
    report = json.loads((ROOT/"hidden"/"hidden.json").read_bytes())
    assert report["games"] == 525 and len(report["profiles"]) == 8
    for name, result in report["profiles"].items():
        floor = result["full_lower"]
        values = []
        for game in result["horizons"]:
            points = game["frontier"]
            assert all(x < a and y > b for (x, y), (a, b) in zip(points, points[1:]))
            assert game["value"] == min(map(max, points)) == max(game["excess"])
            assert 0 <= game["full_lower"] <= floor <= game["value"]
            values.append(game["value"])
        assert values == sorted(values, reverse=True)
        if name != "axis-2-layout":
            assert values[-1] == floor
        print(name, "observed budgets", values, "complete preview", floor)

    profile = report["profiles"]["axis-2-layout"]
    proof = profile["horizons"][2]["clairvoyant"]
    assert proof["upper"] == proof["lower"] == profile["full_lower"]
    records = [json.loads((REPLAY/f"axis-2-{k}.json").read_bytes()) for k in range(2)]
    assert min(allowed(records, proof["word"]).values()) == proof["lower"]
    assert [r["delay"] for r in proof["extension"]] == list(range(3, 9))
    for failure in proof["extension"][:-1]:
        words = failure["words"]
        costs = [allowed(records, word) for word in words]
        assert joint(words, costs, failure["delay"]) == failure["subset_lower"]
    assert proof["extension"][-1]["status"] == "met"
    assert failure["subset_lower"] == profile["horizons"][2]["value"]
    assert joint(words, costs, 8) <= proof["lower"]
    print("delay 7 on the three-word witness", failure["subset_lower"])
    pair_prices = [joint([words[i], words[j]], [costs[i], costs[j]], 7)
                   for i, j in combinations(range(len(words)), 2)]
    assert pair_prices == [55705, 51725, 59217]
    assert words[1][:10] == words[2][:10] and words[1][10] != words[2][10]
    prefixes = [{p[:3] for p, value in options.items() if value <= proof["lower"]}
                for options in costs]
    assert prefixes[1:] == [{(0, 0, 0)}, {(0, 0, 1)}]
    print("pair costs", pair_prices, "admissible layout prefixes", prefixes)


if __name__ == "__main__":
    main()
