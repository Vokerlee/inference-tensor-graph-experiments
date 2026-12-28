"""Single-core matched proof of cost on the archived compact PBQP graphs.

Supply the generic CFN engine with the cost of a feasible descent answer.
It gets that bound for free, whereas both native solvers compute it.
Time model construction and solution separately from interpreter startup.
"""

import ctypes
import hashlib
import json
import os
from pathlib import Path
import random
from statistics import median
import subprocess
import sys
import time

import numpy as np

from pbqp_gram import PAIR, decode, triangular
from pbqp_pivot import kernel


ROOT = Path("reports/statistics/2026-12-28-pbqp-geometry/compact")
LIMIT = 90
ROUNDS = 3


def price(table, labels):
    assert len(labels) == 9 and all(0 <= k < 9 for k in labels)
    unary = sum(int(table[9*i+k]) for i, k in enumerate(labels))
    return unary+sum(int(table[81*(k+1)+9*labels[i]+labels[j]])
                     for k, (i, j) in enumerate(zip(*PAIR, strict=True)))


def toulbar(table, incumbent):
    problem = [table[0].tolist(), int(incumbent)]
    begin = time.perf_counter_ns()
    try:
        job = subprocess.run([sys.executable, "-B", "scripts/pbqp_toulbar.py", "solve"],
                             input=json.dumps(problem), capture_output=True, text=True,
                             timeout=LIMIT)
    except subprocess.TimeoutExpired:
        return dict(timeout=True)
    wall_ns = time.perf_counter_ns()-begin
    if job.returncode:
        raise RuntimeError(job.stderr[-1200:]+job.stdout[-800:])
    record = json.loads(job.stdout.split("RESULT ")[-1].splitlines()[0])
    record["child_wall_ns"] = wall_ns
    return record


def native(table, blocks, pivot, split):
    start = time.perf_counter_ns()
    output = np.empty((1, 31), np.int64)
    if blocks is not None:
        metric, field = decode(table, blocks, "blocks")
        guide, _ = triangular(table, metric, field)
        order = np.arange(9, dtype=np.int64)
        ready = time.perf_counter_ns()
        rc = pivot(table.ctypes.data, guide.ctypes.data, order.ctypes.data,
                   output.ctypes.data, 1, 1)
    else:
        ready = time.perf_counter_ns()
        rc = split(table.ctypes.data, output.ctypes.data, 1, 6, 1)
    end = time.perf_counter_ns()
    if rc:
        raise RuntimeError(f"search failed with code {rc}")
    return dict(cost=int(output[0, 20]), labels=output[0, 21:30].tolist(),
                setup_ns=ready-start, solve_ns=end-ready)


def summarize(trials):
    for method in ("blocks", "reduced", "toulbar"):
        times = []
        for graph in trials:
            runs = [r[method] for r in graph["rounds"]]
            if any(r.get("timeout") for r in runs):
                continue
            times.append(median(r["setup_ns"]+r["solve_ns"] for r in runs))
        print(method, len(times), "completed", [sum(t <= ms*10**6 for t in times)
                                                for ms in (1, 10, 100, 1000, 5000)],
              "median_us", median(times)/1000 if times else None)


def main(model):
    cpu = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpu})
    assert os.sched_getaffinity(0) == {cpu}
    path = ROOT/model/"sample.npz"
    with np.load(path, allow_pickle=False) as data:
        tables = np.ascontiguousarray(data["tables"])
        blocks = np.ascontiguousarray(data["blocks"])
        target = data["target"]
    assert tables.shape == (33, 2997) and blocks.shape == (33, 324)
    assert tables.dtype == blocks.dtype == np.int64
    pivot = kernel()
    split = ctypes.CDLL(str(Path("orders.so").resolve())).replay_orders
    split.argtypes = [ctypes.c_void_p]*2+[ctypes.c_int]*3
    split.restype = ctypes.c_int
    methods = ["blocks", "reduced", "toulbar"]
    rng = random.Random(13810)
    graphs = []
    for i, record in enumerate(target):
        upper = price(tables[i], record[11:20].tolist())
        assert upper == record[10]
        graphs.append(dict(index=i, upper=upper, target=int(record[20]), rounds=[]))
    for rep in range(ROUNDS):
        sequence = list(range(len(graphs)))
        rng.shuffle(sequence)
        for i in sequence:
            graph = graphs[i]
            rng.shuffle(methods)
            row = {}
            table = tables[i:i+1]
            for key in methods:
                if key == "toulbar":
                    answer = toulbar(table, graph["upper"])
                else:
                    side = blocks[i:i+1] if key == "blocks" else None
                    answer = native(table, side, pivot, split)
                if not answer.get("timeout"):
                    assert price(table[0], answer["labels"]) == answer["cost"] == graph["target"]
                row[key] = answer
            graph["rounds"].append(row)
            print(rep, i, *(f"{k}={v.get('solve_ns', 'timeout')}" for k, v in row.items()),
                  flush=True)
            data = dict(cpu=cpu, model=model, sample=hashlib.sha256(path.read_bytes()).hexdigest(),
                        limit_s=LIMIT, graphs=graphs)
            Path("single.json").write_text(json.dumps(data)+"\n")
    summarize(graphs)


if __name__ == "__main__":
    main(sys.argv[1])
