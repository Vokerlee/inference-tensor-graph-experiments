"""Evaluate all interior precision budgets of the three nine-input groups."""

import itertools
import json
import subprocess
import sys
from pathlib import Path
from statistics import median

import numpy as np

from pbqp_stage_costs import GROUPS, descent, exhaustive, fold, nearest


def objective(u, w, plan):
    return sum(int(a[i]) for a, i in zip(u, plan, strict=True)) + sum(
        int(m[plan[i], plan[j]]) for (i, j), m in w.items())


def measure(program, u, w, cost, plan):
    payload = [str(len(u[0])), str(len(u[3]))]
    for v in u + [w[k] for k in sorted(w)]:
        payload.extend(map(str, v.ravel().tolist()))
    data = subprocess.check_output([program], input=" ".join(payload), text=True)
    stats = {}
    order = {}
    for line in data.splitlines():
        rnd, method, t, ns, batch, value, a, b, c, d, rows = map(int, line.split())
        assert (value, (a, b, c, d)) == (cost, plan)
        if rnd < 0:
            continue
        name = ["scan", "row", "project"][method] + str(t)
        order.setdefault(rnd, []).append(name)
        entry = stats.setdefault(name, dict(rows=rows, batch=batch, ns=[]))
        assert rows == entry["rows"] and rnd == len(entry["ns"])
        entry["ns"].append(ns/batch)
    assert len(stats) == 9 and all(len(e["ns"]) == 31 for e in stats.values())
    for name, result in stats.items():
        result["median_ns"] = median(result["ns"])
        times = np.asarray(result["ns"])
        for baseline in {"scan1", "scan"+name[-1]}:
            ratios = np.asarray(stats[baseline]["ns"]) / times
            rng = np.random.default_rng(814)
            sample = np.median(rng.choice(ratios, size=(5000, len(ratios))), axis=1)
            result[baseline] = [float(np.median(ratios)), *np.quantile(sample, [.025, .975])]
    return stats, order


def solve(program, gram, k):
    options = [list(itertools.combinations(g, 1 if len(g) == 3 else k)) for g in GROUPS]
    u, w = fold(gram, options)
    real, float_plan = exhaustive(u, w)
    u = list(map(nearest, u))
    w = {key: nearest(t) for key, t in w.items()}
    cost, plan = exhaustive(u, w)
    assert abs(cost/1e12 - real) <= 5.01e-12
    local = descent(u, w)
    unary = [int(x.argmin()) for x in u]
    assert objective(u, w, plan) == cost
    stats, orders = measure(program, u, w, cost, plan)
    return dict(n=len(u[0]), choices=plan, cost=cost, real=real, float_plan=float_plan,
                local=local, local_gap=objective(u, w, local)-cost,
                unary=unary, unary_gap=objective(u, w, unary)-cost,
                stats=stats, orders=orders)


def summarize(records):
    for model, result in records.items():
        print(model)
        for k, v in result.items():
            ms = v["stats"]
            print(k, v["n"], v["local_gap"], *[
                round(ms[p]["median_ns"]/1000, 2)
                for p in ("scan1", "row1", "project1", "scan4", "row4", "project4")])
    cases = [v for r in records.values() for v in r.values()]
    summary = dict(local_misses=sum(v["local_gap"] > 0 for v in cases),
                   mismatches=sum(v["float_plan"] != v["choices"] for v in cases))
    for group, items in [("all", cases), ("large", [v for v in cases if v["n"] >= 84]),
                         ("small", [v for v in cases if v["n"] < 84])]:
        times = {key: sum(v["stats"][key]["median_ns"] for v in items)
                 for key in items[0]["stats"]}
        data = {}
        for key in times:
            ref = "scan" + key[-1]
            differences = [v["stats"][ref]["median_ns"] - v["stats"][key]["median_ns"]
                           for v in items]
            data[key] = dict(total_ns=times[key], speedup=times[ref]/times[key],
                             wins=sum(d > 0 for d in differences),
                             won_ns=sum(max(0, d) for d in differences),
                             lost_ns=sum(max(0, -d) for d in differences))
        summary[group] = data
    return summary


def main(program, source, out):
    out.mkdir(exist_ok=True)
    records = {}
    for name in ("taesd", "taesdxl"):
        gram = np.asarray(json.loads((source / f"{name}.json").read_text())["gram"])
        records[name] = {k: solve(program, gram, k) for k in range(1, 9)}
        (out / f"{name}-budgets.json").write_text(json.dumps(records[name]) + "\n")
    summary = summarize(records)
    for label, args in [("host", ["lscpu"]), ("compiler", ["g++", "--version"])]:
        summary[label] = subprocess.check_output(args, text=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], *map(Path, sys.argv[2:]))
