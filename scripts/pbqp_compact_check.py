"""Audit output hashes, per-filter certificates and matched wall times."""

import json
from pathlib import Path
from statistics import median


DATA = Path("reports/statistics/2026-12-28-pbqp-export/compact")
MODES = ("original", "pair", "compact1", "compact4", "bounded", "onepercent")


def compare(times, ref, mode, key):
    ratios = [r[ref][key] / r[mode][key] for r in times]
    return (round(median(ratios), 4), sum(x > 1 for x in ratios))


def check(path):
    item = json.loads(path.read_bytes())
    print(item["name"], path.stem)
    assert item["name"] == path.parent.name
    assert len(set(item["train"])) == len(set(item["test"])) == 8
    assert set(item["train"]).isdisjoint(item["test"])
    result = item["records"]
    ref = result["original"]
    assert set(result) == set(MODES)
    trials = item["trials"]
    assert len(trials) == 12
    for run in trials:
        assert set(run) == set(MODES)
        for key, times in run.items():
            assert times["hash"] == result[key]["file"]
            assert times["assignments"] == result[key]["assignments"]
            assert times["setup"] + times["solve"] == times["allocation"]
            assert 0 < times["allocation"] < times["total"]
    for mode in MODES:
        row = result[mode]
        assert len(row["layers"]) == 33 and len(row["mse"]) == 8
        assert min(row["mse"]) >= 0
        if mode in ("compact1", "compact4"):
            for key in ("file", "assignments", "mse"):
                assert ref[key] == row[key]
        losses = []
        changed = 0
        work = 0
        for data, original in zip(row["layers"], ref["layers"], strict=True):
            assert len(data["cost"]) == len(data["nodes"]) == 64
            if mode.startswith("compact"):
                for key in ("digest", "offset", "optimum"):
                    assert data[key] == original[key]
            changed += data["order_changes"] or 0
            work += sum(data["nodes"])
            columns = data["offset"], data["optimum"], data["cost"]
            for i, (d, opt, hi) in enumerate(zip(*columns, strict=True)):
                assert d+opt > 0 and opt <= hi <= 0
                losses.append((hi-opt, d+opt))
                if mode not in ("pair", "onepercent"):
                    assert hi == opt
                if data["lower"] is not None:
                    lo = data["lower"][i]
                    assert lo <= opt
                    if mode == "onepercent":
                        assert 100*(hi-lo) <= max(0, d+lo)
                    else:
                        assert hi == lo
        print(mode, "miss", sum(a > 0 for a, _ in losses),
              "over1", sum(100*a > b for a, b in losses),
              "peak%", round(100*max(a/b for a, b in losses), 4),
              "orders", changed, "work", work, "MSE", round(sum(row["mse"])/8, 8))
        print(mode, "ms", *(round(median(r[mode][k] for r in trials)/1e6, 3)
                            for k in ("allocation", "total")),
              "vs original", *(compare(trials, "original", mode, k)
                               for k in ("allocation", "total")))
    for control, candidate in (("compact1", "compact4"), ("bounded", "onepercent"),
                               ("pair", "onepercent"), ("pair", "compact4")):
        print(control, "over", candidate, *(compare(trials, control, candidate, k)
                                          for k in ("allocation", "total")))
    phases = json.loads((path.parent/"phases.json").read_bytes())[path.stem[-1]]
    assert len(phases) == 3
    for sample in phases:
        assert all(t > 0 for t in sample["times"].values())
        for k in ("file", "assignments"):
            assert sample[k] == phases[0][k]
    print("diagnostic", *(round(median(r["times"][k] / sum(r["times"].values())
                                       for r in phases)*100, 2)
                          for k in ("aligned", "correlated", "proposals", "setup", "solve", "other")))
    print("matches across hosts", phases[0]["file"] == ref["file"],
          phases[0]["assignments"] == ref["assignments"])
    return item["train"], item["test"]


if __name__ == "__main__":
    for model in ("taesd3", "taef1"):
        first = check(DATA/model/"export-0.json")
        second = check(DATA/model/"export-1.json")
        assert first == second[::-1]
