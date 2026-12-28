"""Time independent graph scheduling and first-proof order races at equal worker counts."""

import ctypes
from hashlib import sha256
import json
from pathlib import Path
import random
from statistics import median
import sys
import time

import numpy as np

from pbqp_gram import decode, triangular
from pbqp_order_race import ROOT, library, volumes
from pbqp_pivot import kernel


# The exact best groups on these development graphs, chosen in hindsight
# by the sum of first-finish expansion counts. No latency tuning.
STATIC = {
    "taesd3": [(17,), (3, 14), (5, 14, 17, 20)],
    "taef1": [(3,), (3, 26), (3, 14, 17, 20)],
}
ROUNDS = 15


def ordered(tables, packet, group, fixed):
    n = len(tables)
    metric, field = decode(tables, packet, "blocks")
    if group == "volume" or isinstance(group, tuple) and group[0] == "volume":
        order = np.argsort(-volumes(metric), axis=1, kind="stable")[:, None, :]
        if isinstance(group, tuple):
            backups = np.broadcast_to(fixed[list(group[1:])], (n, len(group)-1, 9))
            order = np.concatenate((order, backups), axis=1)
    elif group == "trace":
        blocks = packet.reshape(n, 9, 36)
        ii, jj = np.triu_indices(8)
        # 9 times trace minus the sum of all entries, in packet units.
        trace = 9*blocks[:, :, ii == jj].sum(axis=2)
        centered = trace-(blocks*(1+(ii != jj).astype(int))).sum(axis=2)
        order = np.argsort(-centered, axis=1, kind="stable")[:, None, :]
    else:
        order = np.broadcast_to(fixed[list(group)], (n, len(group), 9))
    k = order.shape[1]
    order = np.ascontiguousarray(order.reshape(-1, 9), dtype=np.int64)
    coords = (order[:, :, None]*8+np.arange(8)).reshape(n*k, 72)
    batch = np.repeat(np.arange(n), k)
    g = metric[batch[:, None, None], coords[:, :, None], coords[:, None, :]]
    h = field[batch[:, None], coords]
    guide, _ = triangular(tables[batch], g, h)
    return order, guide, k


def trial(tables, packet, spec, fixed, cores, normal, race):
    n = len(tables)
    start = time.perf_counter_ns()
    order, guides, k = ordered(tables, packet, spec, fixed)
    answers = np.empty((n, 31), np.int64)
    args = [a.ctypes.data for a in (tables, guides, order, answers)]
    visits = np.empty((n, k), np.int64) if k > 1 else None
    prepared = time.perf_counter_ns()
    if k > 1:
        rc = race(*args, visits.ctypes.data, n, k, cores)
    else:
        rc = normal(*args, n, cores)
    finished = time.perf_counter_ns()
    if rc:
        raise RuntimeError("no valid proof")
    work = visits.sum() if k > 1 else answers[:, 30].sum()
    assert work >= answers[:, 30].sum()
    stats = dict(setup=prepared-start, solve=finished-prepared,
                 full=finished-start, work=int(work), winner=int(answers[:, 30].sum()))
    return answers, stats


def main(name):
    path = ROOT/name/"sample.npz"
    with np.load(path, allow_pickle=False) as data:
        tables = np.ascontiguousarray(data["tables"])
        packet, expected = data["blocks"], data["target"]
    fixed = library()
    normal = kernel()
    race = ctypes.CDLL(str(Path("orders.so").resolve())).race_pivot
    race.argtypes = [ctypes.c_void_p]*5 + [ctypes.c_int]*3
    race.restype = ctypes.c_int
    specs = {"static1": STATIC[name][0], "static2": STATIC[name][1],
             "static4": STATIC[name][2], "volume": "volume",
             "trace": "trace", "serial": "volume"}
    trials = []
    rng = random.Random(391101)
    for rep in range(-1, ROUNDS):
        methods = list(specs)
        rng.shuffle(methods)
        row = {}
        for method in methods:
            workers = 1 if method == "serial" else 4
            answers, row[method] = trial(tables, packet, specs[method], fixed,
                                         workers, normal, race)
            np.testing.assert_array_equal(answers[:, :30], expected[:, :30])
        if rep >= 0:
            trials.append(row)
    summary = {}
    for method in specs:
        sample = {key: median(r[method][key] for r in trials)
                  for key in trials[0][method]}
        for key in ("full", "solve"):
            ratios = [r[method][key]/r["volume"][key] for r in trials]
            sample[key+"_ratios"] = [min(ratios), median(ratios), max(ratios)]
            sample[key+"_wins"] = sum(x < 1 for x in ratios)
        summary[method] = sample
        print(name, method, sample)
    output = dict(sample=sha256(path.read_bytes()).hexdigest(),
                  name=name, specs=specs, summary=summary, trials=trials)
    Path("native.json").write_text(json.dumps(output, indent=2)+"\n")


if __name__ == "__main__":
    main(sys.argv[1])
