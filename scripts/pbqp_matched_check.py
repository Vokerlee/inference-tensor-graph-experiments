"""Audit matched-order race statistics without a native compiler or NumPy."""

from itertools import combinations
import json
from pathlib import Path
from statistics import median

ROOT = Path("reports/statistics/2026-12-28-pbqp-geometry/races")


def enumerate_groups(record):
    costs = record["counts"]
    assert len(costs) == 32 and len(record["volume"]) == 33
    for extra in range(4):
        def total(ids):
            return sum(min([work] + [costs[i][j] for i in ids])
                       for j, work in enumerate(record["volume"]))

        yield min((total(group), list(group)) for group in combinations(range(32), extra))


def inspect(data, groups):
    rounds = data["trials"]
    assert len(rounds) == 21
    for row in rounds:
        assert row.keys() == groups.keys()
        for method, point in row.items():
            assert point["full"] == point["setup"] + point["solve"]
            assert min(point["setup"], point["solve"]) > 0
            assert point["work"] >= point["winner"] >= groups[method]["ideal"]
            assert row["volume"]["work"] == groups["volume"]["ideal"]
    for method in groups:
        summary = {k: median(row[method][k] for row in rounds) for k in rounds[0][method]}
        for phase in ("solve", "full"):
            ratios = [row[method][phase]/row["volume"][phase] for row in rounds]
            summary[phase+"_ratios"] = [min(ratios), median(ratios), max(ratios)]
            summary[phase+"_wins"] = sum(r < 1 for r in ratios)
            if method == "volume":
                assert all(r == 1 for r in ratios)
            else:
                assert min(ratios) > 1
        assert summary == data["summary"][method]


def check(model):
    source = json.loads((ROOT/model/"race.json").read_bytes())
    result = json.loads((ROOT/"matched"/model/"matched.json").read_bytes())
    assert result["sample"] == source["sample"]
    assert result["name"] == source["model"] == model
    assert (result["warmup"], result["rounds"]) == (2, 21)
    record, = source["records"]
    methods = ["volume", "pair", "triple", "quartet"]
    best = enumerate_groups(record)
    assert result["groups"] == {key: {"ideal": cost, "orders": ids}
                                for key, (cost, ids) in zip(methods, best, strict=True)}
    for service in ("batch", "separate"):
        inspect(result[service], result["groups"])
    print(model, "all order combinations and paired times verified")


if __name__ == "__main__":
    for name in ("taesd3", "taef1"):
        check(name)
