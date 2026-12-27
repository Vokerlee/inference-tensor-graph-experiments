"""Cross-check integer minimizers and retain all randomized paired wall times."""

import json
import subprocess
import sys
from pathlib import Path
from statistics import median

import numpy as np

from pbqp_stage_costs import domains, fold, nearest, plans


def profile(program, record):
    _, gram, target = plans(record)
    u, w = fold(gram, domains())
    assert [len(x) for x in u] == [84, 84, 84, 3]
    payload = [str(len(u[0])), str(len(u[3]))]
    for v in u + [w[k] for k in sorted(w)]:
        payload.extend(map(str, nearest(v).ravel().tolist()))
    output = subprocess.check_output([program], input=" ".join(payload), text=True)
    stats = {}
    orders = {}
    for line in output.splitlines():
        i, name, ns, batch, value, a, b, c, d, rows, workers = line.split()
        assert tuple(map(int, (a, b, c, d))) == target["choices"]
        assert int(value) == target["cost"]
        if int(i) < 0:
            continue
        orders.setdefault(i, []).append(name)
        entry = stats.setdefault(name, dict(rows=int(rows), workers=int(workers), ns=[]))
        assert int(rows) == entry["rows"] and int(workers) == entry["workers"]
        assert int(i) == len(entry["ns"])
        entry["ns"].append(int(ns)/int(batch))
    assert len(stats) == 7 and all(len(e["ns"]) == 31 for e in stats.values())
    for item in stats.values():
        item["median_ns"] = median(item["ns"])
        paired = np.array(stats["scan"]["ns"]) / np.array(item["ns"])
        rng = np.random.default_rng(814)
        sample = np.median(rng.choice(paired, size=(5000, len(paired))), axis=1)
        item["paired_speedup"] = [float(x) for x in np.quantile(sample, [.025, .975])]
        item["median_ratio"] = median(paired.tolist())
    return dict(target=target, stats=stats, orders=orders)


def main(program, source, out):
    out.mkdir(exist_ok=True)
    records = {name: profile(program, json.loads((source / f"{name}.json").read_text()))
               for name in ("taesd", "taesdxl")}
    for label, args in [("host", ["lscpu"]), ("compiler", ["g++", "--version"])]:
        records[label] = subprocess.check_output(args, text=True)
    (out / "timings.json").write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], *map(Path, sys.argv[2:]))
