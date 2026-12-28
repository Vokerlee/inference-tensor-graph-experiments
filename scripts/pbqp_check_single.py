"""Reprice every stored single-core assignment and reproduce the time table."""

from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from statistics import median

import numpy as np


ROOT = Path("reports/statistics/2026-12-28-pbqp-geometry/compact")
SOLVERS = ("blocks", "reduced", "toulbar")
LIMITS_MS = (1, 10, 100, 1000, 5000)


def price(values, labels):
    assert len(labels) == 9 and all(0 <= k < 9 for k in labels)
    offset = 0
    total = 0
    for a in labels:
        total += values[offset+a]
        offset += 9
    for a, b in combinations(labels, 2):
        total += values[offset+9*a+b]
        offset += 81
    assert offset == len(values)
    return total


def verify(name):
    trials = json.loads((ROOT/"single"/name/"single.json").read_bytes())
    path = ROOT/name/"sample.npz"
    assert trials["sample"] == sha256(path.read_bytes()).hexdigest()
    with np.load(path, allow_pickle=False) as data:
        tables = data["tables"].tolist()
        targets = data["target"].tolist()
    assert len(trials["graphs"]) == len(tables) == len(targets) == 33
    summary = {}
    for key in SOLVERS:
        setup, search, complete = [], [], []
        for i, graph in enumerate(trials["graphs"]):
            assert graph["index"] == i and graph["target"] == targets[i][20]
            assert graph["upper"] == price(tables[i], targets[i][11:20])
            rows = [rep[key] for rep in graph["rounds"]]
            assert len(rows) == 3
            for row in rows:
                assert not row.get("timeout")
                assert row["cost"] == graph["target"] == price(tables[i], row["labels"])
                assert row["setup_ns"] > 0 and row["solve_ns"] > 0
                if key == "toulbar":
                    assert row["strict_upper_bound"] == graph["upper"]-row["constant"]+1
                    assert row["child_wall_ns"] >= row["setup_ns"]+row["solve_ns"]
            setup.append(median(r["setup_ns"] for r in rows))
            search.append(median(r["solve_ns"] for r in rows))
            complete.append(median(r["setup_ns"]+r["solve_ns"] for r in rows))
        summary[key] = complete
        print(name, key, "median ns (setup, solve, complete):",
              median(setup), median(search), median(complete),
              "deadlines:", [sum(t <= limit*10**6 for t in complete) for limit in LIMITS_MS],
              "sum of medians:", sum(complete))
    for other in SOLVERS[1:]:
        delta = [t-b for t, b in zip(summary[other], summary["blocks"], strict=True)]
        print(name, other, "vs blocks, faster / tied / slower:",
              sum(d < 0 for d in delta), delta.count(0), sum(d > 0 for d in delta),
              "gains / losses (ns):", -sum(min(0, d) for d in delta),
              sum(max(0, d) for d in delta))


if __name__ == "__main__":
    for model in ("taesd3", "taef1"):
        verify(model)
