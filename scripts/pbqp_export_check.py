"""Audit end-to-end file and graph controls without running either decoder."""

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


if __name__ == "__main__":
    for name in ("taesd3", "taef1"):
        base = Path(sys.argv[1])
        check(name, base/"schedules", "comparison.json", "folded",
              ("split", "reduced", "direct", "folded", "serial", "rows"))
        check(name, base/"ordering", "volume.json", "volume",
              ("split", "fixed", "volume", "serial", "spread"))
        audit(name, base/"audit")
        original = load(base/"ordering"/"images.json")
        confirm = load(base/"confirm"/name/"images.json")
        assert len(original) == len(confirm) == 8
        assert len(set(original.values()) | set(confirm.values())) == 16
        check(name, base/"confirm", "volume.json", "volume",
              ("fixed", "volume", "spread", "reduced"), rounds=12)
