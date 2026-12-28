"""Audit serial-equivalent prefix donations on archived convolution graphs."""

import ctypes
from functools import lru_cache
import json
from pathlib import Path
import random
from statistics import median
import time

import numpy as np


@lru_cache(maxsize=1)
def bindings():
    solve = ctypes.CDLL(str(Path("orders.so").resolve())).solve_portions
    solve.restype = ctypes.c_int
    solve.argtypes = [ctypes.c_void_p]*3 + [ctypes.c_int]*5 + [ctypes.c_void_p]
    return solve


def run(tables, guides, threads, quota):
    result = np.empty((len(tables), 31), np.int64)
    chunks = np.empty(len(tables), np.int64)
    assert tables.flags.c_contiguous and guides.flags.c_contiguous
    assert tables.dtype == guides.dtype == np.int64
    assert tables.shape == (len(tables), 2997) and guides.shape == (len(tables), 5257)
    if bindings()(tables.ctypes.data, guides.ctypes.data, result.ctypes.data,
                  len(tables), threads, 1, 0, quota, chunks.ctypes.data):
        raise ValueError("invalid input to prefix search")
    return result, chunks


def compare(model):
    source = Path("reports/statistics/2026-12-27-pbqp-squares")/model/"sample.npz"
    with np.load(source) as samples:
        records = samples["records"]
        guides = np.ascontiguousarray(samples["guide"])
    tables = np.ascontiguousarray(records[:, :2997])
    expected = records[:, 2997:3027]
    assert expected.shape == (33, 30)
    rng = random.Random(211)
    methods = [(w, n) for w in (1, 4) for n in (0, 512, 2048, 8192, 32768)]
    report = {f"{w}/{n}": dict(ns=[]) for w, n in methods}
    for repeat in range(12):
        rng.shuffle(methods)
        for threads, quota in methods:
            start = time.perf_counter_ns()
            result, chunks = run(tables, guides, threads, quota)
            elapsed = time.perf_counter_ns()-start
            np.testing.assert_array_equal(result[:, :30], expected)
            row = report[f"{threads}/{quota}"]
            if repeat:
                row["ns"].append(elapsed)
            if "prefixes" in row:
                assert row["prefixes"] == result[:, 30].tolist()
                assert row["chunks"] == chunks.tolist()
            row["prefixes"] = result[:, 30].tolist()
            row["chunks"] = chunks.tolist()
    for key, row in report.items():
        serial = report["1/"+key.split("/")[1]]
        for field in ("prefixes", "chunks"):
            assert serial[field] == row[field]
        print(model, key, sum(row["prefixes"]), sum(row["chunks"]), median(row["ns"]), flush=True)
    return report


if __name__ == "__main__":
    values = {name:compare(name) for name in ("taesd3", "taef1")}
    Path("donations.json").write_text(json.dumps(values, indent=2)+"\n")
