"""Separate order effects from changes to the rounded graph or incumbent."""

import ctypes
from functools import lru_cache
import json
from pathlib import Path
import random
from statistics import median
import time

import numpy as np


@lru_cache(maxsize=1)
def kernel():
    solve = ctypes.CDLL(str(Path("orders.so").resolve())).solve_pivot
    solve.restype = ctypes.c_int
    solve.argtypes = [ctypes.c_void_p]*4 + [ctypes.c_int]*2
    return solve


def order_by(guide, rule):
    n = len(guide)
    indices = np.broadcast_to(np.arange(9), (n, 9)).copy()
    if rule == "fixed":
        return guide, indices
    vectors = guide[:, 73:].astype(float).reshape(n, 9, 8, 72)
    if rule == "reverse":
        indices = indices[:, ::-1].copy()
    else:
        if rule == "distinct":
            # Count distinct nonzero rows and the common zero reference.
            same = (vectors[:, :, :, None] == vectors[:, :, None]).all(axis=-1)
            duplicates = np.tril(same, -1).any(axis=-1) | (vectors == 0).all(axis=-1)
            priority = np.count_nonzero(duplicates, axis=-1)
        else:
            # Mean squared pair distance up to a common factor.
            priority = (9*(vectors*vectors).sum(axis=(2, 3))
                        - (vectors.sum(axis=2)**2).sum(axis=2))
            if rule == "narrow":
                priority = -priority
        indices = np.argsort(-priority, axis=1, kind="stable").astype(np.int64)
    values = vectors[np.arange(n)[:, None], indices].reshape(n, 72, 72)
    # Right orthogonal change of basis restores block triangular support.
    q, upper = np.linalg.qr(values[:, ::-1].transpose(0, 2, 1))
    v = upper.transpose(0, 2, 1)[:, ::-1, ::-1]
    origin = (guide[:, None, 1:73] @ q)[:, 0, ::-1]
    data = np.column_stack((origin, v.reshape(n, -1)))
    out = guide.copy()
    out[:, 1:] = np.clip(np.rint(data), -5000000, 5000000).astype(np.int64)
    return out, indices


def compare(model):
    source = Path("reports/statistics/2026-12-27-pbqp-squares")/model/"sample.npz"
    with np.load(source) as samples:
        records = samples["records"]
        guide = np.ascontiguousarray(samples["guide"])
    tables = np.ascontiguousarray(records[:, :2997])
    expected = records[:, 2997:3027]
    n = len(tables)
    assert tables.dtype == guide.dtype == np.int64
    assert guide.shape == (n, 5257) and tables.shape == (n, 2997)
    result = np.empty((n, 31), np.int64)
    rng = random.Random(1319)
    rules = ["fixed", "reverse", "wide", "narrow", "distinct"]
    report = {key:dict(ns=[], setup=[]) for key in rules}
    solve = kernel()
    for r in range(10):
        rng.shuffle(rules)
        for key in rules:
            start = time.perf_counter_ns()
            basis, indices = order_by(guide, key)
            assert indices.dtype == np.int64 and indices.flags.c_contiguous
            prepared = time.perf_counter_ns()
            if solve(tables.ctypes.data, basis.ctypes.data, indices.ctypes.data,
                     result.ctypes.data, n, 4):
                raise ValueError(key)
            elapsed = time.perf_counter_ns()-start
            np.testing.assert_array_equal(result[:, :30], expected)
            row = report[key]
            if r:
                row["ns"].append(elapsed)
                row["setup"].append(prepared-start)
            assert row.setdefault("nodes", result[:, 30].tolist()) == result[:, 30].tolist()
            row["indices"] = indices.tolist()
    for key, row in report.items():
        print(model, key, sum(row["nodes"]), max(row["nodes"]),
              median(row["ns"]), median(row["setup"]), flush=True)
    return report


if __name__ == "__main__":
    data = {m:compare(m) for m in ("taesd3", "taef1")}
    Path("pivot.json").write_text(json.dumps(data, indent=2)+"\n")
