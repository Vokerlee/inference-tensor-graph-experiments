"""Audit masks against the original quadratic and compare preprocessing-inclusive times."""

import json
from pathlib import Path
from statistics import median
import subprocess
import sys

import numpy as np

from pbqp_frontier import site_model, verify


METHODS = ("full", "screened", "exchange", "conditional", "scan",
           "direct", "direct_local", "heuristic")


def run(program, record):
    q = site_model(record)
    text = " ".join(map(str, q[np.triu_indices(30)].tolist()))
    data = subprocess.check_output([program], input=text, text=True, timeout=160)
    counts, orders, timing, plans = {}, {}, {}, {}
    for line in data.splitlines():
        label, *values = line.split()
        numbers = list(map(int, values))
        if label == "budget":
            b, *entry = numbers
            plans[b] = verify(entry, b, q)
        elif label == "counts":
            idx, misses, groups, probes, leaves, tests, *sizes = numbers
            cells = sum(a*b for i, a in enumerate(sizes) for b in sizes[:i])
            counts[METHODS[idx]] = dict(misses=misses, groups=groups, probes=probes, leaves=leaves,
                                       tests=tests, sizes=sizes, cells=cells)
        else:
            assert label == "run"
            rnd, idx, workers, *durations = numbers
            key = METHODS[idx] + str(workers)
            orders.setdefault(rnd, []).append(key)
            rows = timing.setdefault(key, [])
            assert len(rows) == rnd and len(durations) == 4
            rows.append(durations)
    assert len(plans) == 382 and len(counts) == len(METHODS)
    assert len(timing) == 2*len(METHODS) and all(len(r) == 31 for r in timing.values())
    times = {key: dict(total=median(map(sum, rows)), phases=list(map(median, zip(*rows))))
             for key, rows in timing.items()}
    ratios = {}
    for mode in METHODS[2:]:
        for workers in ("1", "4"):
            key = mode + workers
            for ref in ("full" + workers, "screened" + workers, mode + "1",
                        "scan" + workers, "heuristic" + workers):
                paired = np.sum(timing[ref], axis=1)/np.sum(timing[key], axis=1)
                rng = np.random.default_rng(814)
                samples = np.median(rng.choice(paired, (5000, len(paired))), axis=1)
                ratios[f"{ref}/{key}"] = [float(np.median(paired)), *np.quantile(samples, [.025, .975])]
    return dict(counts=counts, times_ns=times, ratios=ratios, plans=plans, timing=timing, orders=orders)


def main(program, source, out):
    out.mkdir(exist_ok=True)
    for name in ("taesd", "taesdxl"):
        result = run(program, json.loads((source / f"{name}.json").read_text()))
        (out / f"{name}.json").write_text(json.dumps(result) + "\n")
    for path, args in [("cpu", ["lscpu"]), ("compiler", ["g++", "--version"])]:
        (out / f"{path}.txt").write_text(subprocess.check_output(args, text=True))


if __name__ == "__main__":
    main(sys.argv[1], *map(Path, sys.argv[2:]))
