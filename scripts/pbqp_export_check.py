"""Audit end-to-end file and graph controls without running either decoder."""

from itertools import combinations
import json
from pathlib import Path
from statistics import median
import sys


def load(path):
    return json.loads(path.read_bytes())


def check(model, root, filename, reference, methods, rounds=5):
    directory = root/model
    trials = load(directory/filename)
    assert len(trials) == rounds+1 and all(set(t) == set(methods) for t in trials)
    for field in ("costs", "assignments", "hash"):
        hashes = {x[field] for t in trials for x in t.values()}
        assert len(hashes) == 1 and len(hashes.pop()) == 64
    for row in (r for t in trials for r in t.values()):
        assert row["setup"] + row["solve"] == row["allocation"]
        assert row["total"] >= row["allocation"] + row["proposals"] + row["tables"]
    if reference == "folded":
        active = set(methods)-{"split", "reduced"}
        assert len({(t[k]["nodes"], t[k]["peak"]) for t in trials for k in active}) == 1
        assert trials[0]["direct"]["nodes"] > 0
    else:
        census = load(directory/"counts.json")
        for key in set(methods)-{"split", "reduced"}:
            values = census["volume" if key == "serial" else key]
            remaining = values["remaining"]
            assert len(remaining) == 2079 and len(values["pilot"]) == 33
            assert all(t[key]["nonpilot"] == sum(remaining) for t in trials)
            assert all(t[key]["peak"] == max(remaining) for t in trials)
        fixed = census["fixed"]["remaining"]
        for key, counts in sorted(census.items()):
            v = counts["remaining"]
            if rounds == 12:
                full = v + counts["pilot"]
                fixed_all = fixed + census["fixed"]["pilot"]
                pairs = zip(full, fixed_all, strict=True)
                wins = sum(a < b for a, b in pairs)
                changes = [counts["pilot"][i] + sum(v[i*63:i*63+63])
                           - census["fixed"]["pilot"][i] - sum(fixed[i*63:i*63+63])
                           for i in range(33)]
                print(model, key, "full", sum(full), max(full), wins,
                      "layer wins", sum(d < 0 for d in changes))
                continue
            groups = [sum(v[i:i+63]) for i in range(0, len(v), 63)]
            control = [sum(fixed[i:i+63]) for i in range(0, len(v), 63)]
            wins = sum(x < y for x, y in zip(v, fixed, strict=True))
            losses = sum(x > y for x, y in zip(v, fixed, strict=True))
            print(model, key, "visits", sum(v), max(v), "row wins/losses", wins, losses,
                  "layer wins", sum(x < y for x, y in zip(groups, control, strict=True)))
    measured = trials[1:]
    for key in methods:
        medians = [median(t[key][field] for t in measured)/1e9
                   for field in ("setup", "solve", "allocation", "proposals", "total")]
        print(model, key, "time", *(round(t, 4) for t in medians))
        for field in ("solve", "allocation", "total"):
            ratios = [t[key][field]/t[reference][field] for t in measured]
            print(model, key, field, *(round(f(ratios), 4) for f in (median, min, max)))
            if rounds == 12 and field == "total":
                print(model, key, "faster than volume", sum(x < 1 for x in ratios),
                      "paired middle eight", *(round(x, 4) for x in sorted(ratios)[2:10:7]))


def audit(model, root):
    data = load(root/model/"audit.json")
    evidence, layers = data["summary"], data["layers"]
    assert evidence["model"] == model and evidence["bytes"] == 524108
    assert len(layers) == 33 and evidence["graphs"] == 2112
    for field in ("tables", "assignments", "sha256"):
        assert len(bytes.fromhex(evidence[field])) == 32
    fields = ("vs_intact", "vs_single", "vs_pairs", "label_loss", "code_loss")
    for row in layers:
        assert set(row) == set(fields)
        assert all(len(values) == 64 for values in row.values())
        for intact, first, pair, labels, codes in zip(*(row[f] for f in fields), strict=True):
            assert intact >= first >= pair >= 0
            assert 45 >= labels >= codes >= 0
    for key in fields:
        values = [v for layer in layers for v in layer[key]]
        assert all(type(v) is int for v in values)
        count = sum(x > 0 for x in values)
        assert evidence["nonzero"][key] == count
        print(model, key, "nonzero", count, "worst", max(values),
              "layers", sum(any(item[key]) for item in layers))


def radius(model, root):
    data = load(root/model/"radii.json")
    s = data["audit"]
    assert s["model"] == model and s["graphs"] == data["total"] == 2112
    assert s["nonzero"]["code_loss"] == 0
    histogram, recovered = [0]*10, [0]*10
    seen = set()
    for row in data["rows"]:
        key = row["layer"], row["channel"]
        assert key not in seen and 0 <= key[0] < 33 and 0 <= key[1] < 64
        seen.add(key)
        local, *start = row["pair"]
        graph, d = row["graph"], row["radius"]
        assert 3 <= d <= 9
        histogram[d] += 1
        sites = [i for i in range(9) if start[i] != row["nearest"][i]]
        assert sites == graph["sites"] and len(sites) == d
        best = local
        for k in range(10):
            if str(k) in row["by_distance"]:
                count, value, word = row["by_distance"][str(k)]
                assert count > 0 and value < local and k >= d
                labels = [word//9**j % 9 for j in reversed(range(9))]
                assert sum(a != b for a, b in zip(labels, start, strict=True)) == k
                if k == d:
                    assert labels == row["nearest"] and local-value == graph["gain"]
                best = min(value, best)
            recovered[k] += local-best
        assert best == row["exact"]
        pairs = list(combinations(range(d), 2))
        costs = []
        for mask in range(1 << d):
            active = [bool(mask & (1 << i)) for i in range(d)]
            cost = sum(v for i, v in enumerate(graph["unary"]) if active[i])
            cost += sum(v for (i, j), v in zip(pairs, graph["edges"], strict=True)
                        if active[i] and active[j])
            costs.append(cost)
        assert min(costs[:-1]) == 0 and costs[-1] == -graph["gain"]
        cuts = [costs[i]+costs[-1-i]-costs[-1] for i in range(1, len(costs)-1)]
        assert min(cuts) == graph["weakest_cut"] >= graph["gain"]
    assert sum(histogram) == s["nonzero"]["vs_pairs"]
    assert histogram == data["histogram"] and recovered == data["recovered"]
    assert set(map(int, data["samples"])) == {i for i, x in enumerate(histogram) if x}
    for size, sample in data["samples"].items():
        row = data["rows"][sample["index"]]
        assert row["radius"] == int(size)
        assert sample["gain"] == row["graph"]["gain"] == max(
            x["graph"]["gain"] for x in data["rows"] if x["radius"] == int(size))
        table = sample["tables"]
        assert len(table) == 2997
        original, *base = row["pair"]
        for mask in range(1 << int(size)):
            labels, delta = base.copy(), 0
            graph = row["graph"]
            for i, pos in enumerate(graph["sites"]):
                if mask >> i & 1:
                    labels[pos] = row["nearest"][pos]
                    delta += graph["unary"][i]
            delta += sum(w for (i, j), w in zip(combinations(range(int(size)), 2),
                                                graph["edges"], strict=True)
                         if mask >> i & 1 and mask >> j & 1)
            raw = sum(table[9*i+a] for i, a in enumerate(labels))
            raw += sum(table[81+81*k+9*a+b] for k, (a, b) in enumerate(combinations(labels, 2)))
            assert raw == original+delta
    print(model, histogram, recovered)


if __name__ == "__main__":
    for name in ("taesd3", "taef1"):
        base = Path(sys.argv[1])
        check(name, base/"schedules", "comparison.json", "folded",
              ("split", "reduced", "direct", "folded", "serial", "rows"))
        check(name, base/"ordering", "volume.json", "volume",
              ("split", "fixed", "volume", "serial", "spread"))
        audit(name, base/"audit")
        radius(name, base/"radii")
        original = load(base/"ordering"/"images.json")
        confirm = load(base/"confirm"/name/"images.json")
        assert len(original) == len(confirm) == 8
        assert len(set(original.values()) | set(confirm.values())) == 16
        check(name, base/"confirm", "volume.json", "volume",
              ("fixed", "volume", "spread", "reduced"), rounds=12)
