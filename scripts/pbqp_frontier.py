"""Audit all attainable A4 volumes and certify the PBQP cost at each volume."""

import json
import subprocess
import sys
from pathlib import Path
from statistics import median

import numpy as np

from pbqp_stage_costs import SCALE

METHOD = ("separate", "shared", "descent", "screened", "unrefined")


def site_model(record):
    g = np.asarray(record["gram"])
    v = np.triu(2 * g[1:, 1:], k=1) + np.diag(np.diag(g)[1:] + 2 * g[0, 1:])
    return np.rint(SCALE * v).astype(np.int64)


def verify(entry, b, q):
    score, *masks = entry
    assert len(masks) == 4 and all(0 <= m < 2**k for m, k in zip(masks, [9, 9, 9, 3]))
    sites = [i for i in range(30) if masks[i//9] & (1 << (i%9))]
    assert sum(4**(i//9) for i in sites) == b
    assert int(q[np.ix_(sites, sites)].sum()) == score
    return dict(cost=score, sites=sites)


def independent(q):
    """Exact knapsack frontier for the additive single-site control."""
    dp = {0: (0, [])}
    for i, v in enumerate(q.diagonal().tolist()):
        for b, (cost, old) in sorted(dp.items(), reverse=True):
            target = b + 4**(i//9)
            dp[target] = min(dp.get(target, (10**18, [])), (cost + v, old + [i]))
    return dp


def run(program, record):
    q = site_model(record)
    text = " ".join(map(str, q[np.triu_indices(30)].tolist()))
    data = subprocess.check_output([program], input=text, text=True, timeout=220)
    tables = {name: {} for name in METHOD}
    seeds = {}
    timings = {}
    orders = {}
    for line in data.splitlines():
        label, *values = line.split()
        numbers = list(map(int, values))
        if label == "reference":
            reference_ns, = numbers
        elif label == "run":
            rnd, mode, workers, fold, index, search = numbers
            key = METHOD[mode] + str(workers)
            orders.setdefault(rnd, []).append(key)
            rows = timings.setdefault(key, [])
            assert len(rows) == rnd
            rows.append([fold, index, search])
        else:
            assert label == "bucket"
            mode, b, histograms, probes, leaves, *entry = numbers
            tables[METHOD[mode]][b] = dict(histograms=histograms, probes=probes, leaves=leaves,
                                          **verify(entry[:5], b, q))
            if mode == 1:
                seeds[b] = verify(entry[5:], b, q)
    assert len(timings) == 10 and all(len(r) == 31 for r in timings.values())
    assert all(len(table) == 382 for table in tables.values()) and len(seeds) == 382
    optimum = tables["shared"]
    for b in range(382):
        assert tables["descent"][b]["cost"] == tables["screened"][b]["cost"]
        for method in ("separate", "unrefined"):
            for key in ("sites", "cost"):
                assert tables[method][b][key] == optimum[b][key]
    controls = {}
    for b, (_, sites) in independent(q).items():
        controls[b] = dict(sites=sites, cost=int(q[np.ix_(sites, sites)].sum()))
    assert len(controls) == 382
    gaps = {}
    for label, method in [("independent", controls), ("seed", seeds), ("descent", tables["descent"])]:
        diffs = [method[b]["cost"] - optimum[b]["cost"] for b in range(382)]
        assert min(diffs) >= 0
        gaps[label] = dict(misses=sum(x > 0 for x in diffs), sum=sum(diffs), worst=max(diffs))
    total = {label: {k: sum(row[k] for row in rows.values())
                     for k in ("histograms", "probes", "leaves")}
             for label, rows in tables.items()}
    times = {key: dict(median_ns=median(map(sum, rows)), median_search_ns=median(x[2] for x in rows))
             for key, rows in timings.items()}
    ratios = {}
    for key in ("shared", "unrefined"):
        for t in ("1", "4"):
            for ref in ["separate"+t, "screened"+t, key+"1"]:
                target = key+t
                r = np.sum(timings[ref], axis=1)/np.sum(timings[target], axis=1)
                samples = np.random.default_rng(814).choice(r, size=(5000, len(r)))
                ratios[f"{ref}/{target}"] = [float(np.median(r)), *np.quantile(
                    np.median(samples, axis=1), [.025, .975])]
    return dict(gaps=gaps, totals=total, times=times, exhaustive_ns=reference_ns,
                paired_ratios=ratios,
                paired_ns=timings, orders=orders, table=optimum, seeds=seeds,
                independent=controls, descent=tables["descent"], separate=tables["separate"],
                screened=tables["screened"], unrefined=tables["unrefined"])


def main(program, source, out):
    out.mkdir(exist_ok=True)
    for name in ("taesd", "taesdxl"):
        result = run(program, json.loads((source / f"{name}.json").read_text()))
        (out / f"{name}-frontier.json").write_text(json.dumps(result) + "\n")
    for path, args in [("cpu", ["lscpu"]), ("compiler", ["g++", "--version"])]:
        (out / f"{path}.txt").write_text(subprocess.check_output(args, text=True))


if __name__ == "__main__":
    main(sys.argv[1], *map(Path, sys.argv[2:]))
