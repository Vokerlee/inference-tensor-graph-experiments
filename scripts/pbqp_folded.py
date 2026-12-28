"""Check folded prefix cost evaluation on archived convolution graphs."""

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
    solve = ctypes.CDLL(str(Path("orders.so").resolve())).solve_folded
    solve.restype = ctypes.c_int
    solve.argtypes = [ctypes.c_void_p]*3 + [ctypes.c_int]*3
    return solve


def run(tables, guides, threads, folded):
    result = np.empty((len(tables), 31), np.int64)
    assert tables.flags.c_contiguous and guides.flags.c_contiguous
    assert tables.dtype == guides.dtype == np.int64
    assert tables.shape == (len(tables), 2997) and guides.shape == (len(tables), 5257)
    if bindings()(tables.ctypes.data, guides.ctypes.data, result.ctypes.data,
                  len(tables), threads, folded):
        raise ValueError("invalid input to prefix search")
    return result


def compare(model):
    source = Path("reports/statistics/2026-12-27-pbqp-squares")/model/"sample.npz"
    with np.load(source) as samples:
        records = samples["records"]
        guides = np.ascontiguousarray(samples["guide"])
    tables = np.ascontiguousarray(records[:, :2997])
    expected = records[:, 2997:3028]
    assert expected.shape == (33, 31)
    rng = random.Random(211)
    methods = [(w, n) for w in (1, 4) for n in (0, 1)]
    report = {f"{w}/{n}": dict(ns=[]) for w, n in methods}
    for repeat in range(12):
        rng.shuffle(methods)
        for threads, folded in methods:
            start = time.perf_counter_ns()
            result = run(tables, guides, threads, folded)
            elapsed = time.perf_counter_ns()-start
            np.testing.assert_array_equal(result, expected)
            row = report[f"{threads}/{folded}"]
            if repeat:
                row["ns"].append(elapsed)
            if "prefixes" in row:
                assert row["prefixes"] == result[:, 30].tolist()
            row["prefixes"] = result[:, 30].tolist()
    for key, row in report.items():
        serial = report["1/"+key.split("/")[1]]
        for field in ("prefixes",):
            assert serial[field] == row[field]
        print(model, key, sum(row["prefixes"]), median(row["ns"]), flush=True)
    return report


if __name__ == "__main__":
    values = {name:compare(name) for name in ("taesd3", "taef1")}
    Path("folded.json").write_text(json.dumps(values, indent=2)+"\n")
