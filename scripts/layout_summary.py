"""Cross-check the request census and extract paired native dispatch times."""

from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median
import sys


def summarize(path, record, census, cuts):
    times, digests = defaultdict(dict), defaultdict(set)
    with path.open() as f:
        for row in csv.DictReader(f):
            r, m = int(row["round"]), int(row["method"])
            assert r not in times[m]
            times[m][r] = int(row["elapsed_ns"])
            digests[m].add(row["sum"])
    assert set(times) == {0, 1, 2}
    assert all(set(values) == set(range(31)) for values in times.values())
    assert all(len(s) == 1 for s in digests.values()) and digests[1] == digests[2]
    h = max(map(int, census["peak"]))
    assert record["h"] == cuts["minimum"] == h
    assert sum(census["peak"].values()) == census["words"]
    assert sum(record["reads"].values()) == 4096 * len(census["cuts"])
    print(path.stem, "h", h, "B", record["dense_bytes"], record["packed_bytes"],
          "ns/plan", *(round(median(times[m].values())/4096, 2) for m in range(3)))
    ratios = [times[0][i]/times[2][i] for i in range(31)]
    print("full/compact", *(round(fn(ratios), 3) for fn in (min, median, max)),
          "wins", sum(x > 1 for x in ratios))
    print("peak %", [round(100*c/census["words"], 5) for c in census["peak"].values()])


def main(root):
    def read(name):
        return json.loads((root/name).read_bytes())

    records, census, cuts = read("native/tables.json"), read("earliest.json"), read("cuts.json")
    assert len(records) == 8
    for name in sorted(records):
        summarize(root/f"native/{name}.csv", records[name], census[name], cuts[name])
        results = read("regret/regret.json")[name]
        prices = [v["excess_ns"] for v in results]
        assert len(prices) == records[name]["h"] + 1 and prices[-1] == 0
        assert prices == sorted(prices, reverse=True)
        for lower, loss in zip(cuts[name]["conflicts"], prices[:-1], strict=True):
            assert 0 < lower["margin_ns"] <= loss
        for row in results:
            assert row["cost_ns"]-row["minimum_ns"] == row["excess_ns"]
        print("deadline losses in ns", prices)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
