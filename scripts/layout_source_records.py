"""Cross-check source delay, table sizes and randomized endpoint timings."""

from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median
import sys


NAMES = ("direct", "sender", "receiver", "combined")


def timings(path):
    samples = defaultdict(dict)
    digests = {key: set() for key in NAMES}
    with path.open() as stream:
        for record in csv.DictReader(stream):
            r, i, t = map(int, (record["round"], record["method"], record["elapsed_ns"]))
            assert 0 <= i < len(NAMES) and i not in samples[r] and t > 0
            samples[r][i] = t
            digests[NAMES[i]].add(record["sum"])
    assert set(samples) == set(range(31))
    assert all(len(row) == len(NAMES) for row in samples.values())
    assert all(len(hashes) == 1 for hashes in digests.values())
    assert digests["direct"] == digests["receiver"] == digests["combined"]
    result = {}
    for i, method in enumerate(NAMES):
        values = [row[i]/4096 for row in samples.values()]
        ratios = [row[i]/row[0] for row in samples.values()]
        result[method] = dict(median_ns=median(values), minimum_ns=min(values),
                              maximum_ns=max(values), paired_ratio=median(ratios),
                              faster=sum(v < 1 for v in ratios))
    return result


def horizon(case, hist):
    assert set(map(int, hist)) == {i for i, b in enumerate(case, 1) if b}
    assert all(sum(counts) == 2**36 and len(counts) == 13 for counts in hist.values())
    return max(j-int(i) for i, row in hist.items() for j, v in enumerate(row) if v)


def check(directory):
    def load(name):
        return json.loads((directory/(name+".json")).read_bytes())

    previous, first, second = load("sender"), load("regrouped"), load("bounded")
    images = load("source")
    for name in ("axis-2-0", "axis-2-1"):
        old = previous[name]["37"]
        new = second[name]
        same = old["packets"]
        more = new["38"]["widths"]
        assert same == new["37"]["widths"] == first[name]["widths"]
        assert sum(more) == 38 and sum(same) == 37 and same[0] == more[0]
        assert all(x <= y <= 3 for x, y in zip(same[1:], more[1:], strict=True))
        lead = [horizon(same, old["word_counts"]), horizon(same, first[name]["histograms"])]
        for choice in ("37", "38"):
            item = new[choice]
            image = images[name][choice]
            assert image["routes"] == image["equal"] == 64
            assert image["receiver_bytes"] == item["bytes"]
            lead.append(horizon(item["widths"], item["histograms"]))
        assert lead == ([9, 5, 4, 3] if name.endswith("-0") else [10, 6, 4, 3])
        print(name, "lookahead", lead, "timings", timings(directory/(name+".csv")))


if __name__ == "__main__":
    check(Path(sys.argv[1]))
