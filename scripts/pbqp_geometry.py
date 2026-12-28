"""Test ordering by the geometry of the next settled coordinate block."""

import json
from pathlib import Path
import random
from statistics import median
import time

import numpy as np

from pbqp_pivot import kernel, order_by


def order(guide, rule):
    if rule in ("fixed", "wide"):
        return order_by(guide, rule)
    n = len(guide)
    x = guide[:, 73:].astype(float).reshape(n, 9, 8, 72)
    # Center all nine labels including the implicit zero label.
    center = x.sum(axis=2, keepdims=True)/9
    centered = np.concatenate((-center, x-center), axis=2)
    if rule == "volume":
        # Penalize many nearly indistinguishable labels. Use a common
        # row-wide scale, independent of vertex indices.
        gram = centered @ centered.swapaxes(-1, -2)
        ridge = np.maximum(1, (centered**2).sum(axis=(1, 2, 3))/81)
        score = np.linalg.slogdet(np.eye(9) + gram/ridge[:, None, None, None])[1]
        indices = np.argsort(-score, axis=1, kind="stable")
    elif rule in ("greedy", "separate"):
        # Estimate how strongly a label can affect the settled prefix.
        # Each diagonal block of the inverse metric yields the conditional
        # Gram matrix after relaxing all later groups to real coefficients.
        a = x.reshape(n, 72, 72)
        gram = a @ a.transpose(0, 2, 1)
        ridge = np.maximum(1, np.trace(gram, axis1=1, axis2=2)*1e-8/72)
        inv = np.linalg.inv(gram + np.eye(72)*ridge[:, None, None])
        left = np.broadcast_to(np.arange(9), (n, 9)).copy()
        indices = np.empty_like(left)
        for k in range(8):
            b = 9-k
            positions = np.arange(b)
            tiles = inv.reshape(n, b, 8, b, 8).transpose(0, 1, 3, 2, 4)
            diag = np.linalg.inv(tiles[:, positions, positions])
            squared = np.diagonal(diag, axis1=2, axis2=3)
            if rule == "greedy":
                score = 9*squared.sum(axis=2)-diag.sum(axis=(2, 3))
            else:
                d = squared[..., None] + squared[:, :, None, :] - 2*diag
                distance = np.concatenate((squared, d[:, :, *np.triu_indices(8, 1)]), axis=2)
                score = np.sqrt(np.maximum(0, distance)).sum(axis=2)
            drop = score.argmax(axis=1)
            rows = np.arange(n)
            indices[:, k] = left[rows, drop]
            keep = np.broadcast_to(positions, (n, b))[positions != drop[:, None]].reshape(n, b-1)
            left = left[rows[:, None], keep]
            tile = tiles[rows[:, None], keep, drop[:, None]].reshape(n, -1, 8)
            rest = tiles[rows[:, None, None], keep[:, :, None], keep[:, None, :]]
            rest = rest.transpose(0, 1, 3, 2, 4).reshape(n, (b-1)*8, (b-1)*8)
            inv = rest - (tile @ diag[rows, drop]) @ tile.transpose(0, 2, 1)
        indices[:, 8] = left[:, 0]
    else:
        raise ValueError(rule)

    values = x[np.arange(n)[:, None], indices].reshape(n, 72, 72)
    q, upper = np.linalg.qr(values[:, ::-1].transpose(0, 2, 1))
    v = upper.transpose(0, 2, 1)[:, ::-1, ::-1]
    origin = (guide[:, None, 1:73] @ q)[:, 0, ::-1]
    data = np.column_stack((origin, v.reshape(n, -1)))
    out = guide.copy()
    out[:, 1:] = np.clip(np.rint(data), -5000000, 5000000).astype(np.int64)
    return out, indices.astype(np.int64)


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
    rules = ["fixed", "wide", "volume", "greedy", "separate"]
    report = {key:dict(ns=[], setup=[]) for key in rules}
    solve = kernel()
    for r in range(10):
        rng.shuffle(rules)
        for key in rules:
            start = time.perf_counter_ns()
            basis, indices = order(guide, key)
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
    Path("geometry.json").write_text(json.dumps(data, indent=2)+"\n")
