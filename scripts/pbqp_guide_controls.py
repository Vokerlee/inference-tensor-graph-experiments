"""Separate guidance, exact integer compensation and duplicate elimination."""

import ctypes
import json
from pathlib import Path
import sys
import time

import numpy as np

from numpy.ctypeslib import ndpointer


def guided(tables, guide, threads, aliases=True):
    """Call the standalone C ABI on exactly one sampled row per layer."""
    routine = ctypes.CDLL(str(Path("orders.so").resolve())).solve_squares
    routine.argtypes = [ndpointer(np.int64, shape=(33, width), flags="C_CONTIGUOUS")
                        for width in (2997, 5257, 31)]+[ctypes.c_int]*3
    routine.restype = ctypes.c_int
    output = np.empty((33, 31), np.int64)
    if routine(tables, guide, output, 33, threads, int(aliases)):
        raise ValueError("input failed the integer range or support checks")
    return output


EDGES = np.triu_indices(9, 1)


def guide_terms(guide):
    """Integer objective represented by the rounded factor alone."""
    origin = guide[:, 1:73]
    v = guide[:, 73:].reshape(-1, 72, 72)
    unary = ((v+2*origin[:, None])*v).sum(2).reshape(-1, 9, 8)
    pair = 2*(v@v.transpose(0, 2, 1)).reshape(-1, 9, 8, 9, 8)
    pair = pair.transpose(0, 1, 3, 2, 4)[:, EDGES[0], EDGES[1]]
    unary = np.pad(unary, ((0, 0), (0, 0), (1, 0)))
    pair = np.pad(pair, ((0, 0), (0, 0), (1, 0), (1, 0)))
    return np.ascontiguousarray(np.column_stack((unary.reshape(len(v), -1),
                                                pair.reshape(len(v), -1))))


def diagonal_completion(tables):
    """One table-only surrogate. Fill missing blocks by a scalar diagonal."""
    n = len(tables)
    gram = np.zeros((n, 9, 9, 8, 8))
    gram[:, EDGES[0], EDGES[1]] = tables[:, 81:].reshape(n, 36, 9, 9)[:, :, 1:, 1:]/2
    gram = gram.transpose(0, 1, 3, 2, 4).reshape(n, 72, 72)
    gram = gram+gram.transpose(0, 2, 1)
    # A shift greater than the magnitude of the smallest eigenvalue
    # makes the completion positive definite. Subtract the added
    # diagonal from the unary part because indicators are binary.
    ridge = np.maximum(1., -1.25*np.linalg.eigvalsh(gram)[:, 0])
    gram += np.eye(72)*ridge[:, None, None]
    unary = tables[:, :81].reshape(n, 9, 9)[:, :, 1:].reshape(n, 72)
    linear = (unary-ridge[:, None])*.5
    u = np.linalg.cholesky(gram[:, ::-1, ::-1])[:, ::-1, ::-1]
    center = np.linalg.solve(u, linear[:, :, None]).reshape(n, 72)
    raw = np.column_stack((center, u.reshape(n, -1)))
    cap = np.minimum(4999999/np.maximum(np.abs(raw).max(1), 1.),
                     np.sqrt(1e15/np.maximum(1, np.abs(tables).max(1))))
    assert np.isfinite(cap).all() and cap.min() >= 1
    multiplier = 2**np.floor(np.log2(np.minimum(cap, 1024))).astype(np.int64)
    return np.column_stack((multiplier**2, np.rint(raw*multiplier[:, None]).astype(np.int64)))


def coarsen(guide, peak):
    """Use a smaller power-of-two scale per row. Never adjust the objective."""
    data = guide[:, 1:]
    required = np.maximum(1., np.abs(data).max(1)/peak)
    factor = 2**np.ceil(np.log2(required)).astype(np.int64)
    # Factors may exceed the original integer multiplier. To represent
    # the fractional scale exactly we instead round on the coarser grid
    # and express the resulting vectors in their original units.
    rounded = np.rint(data/factor[:, None]).astype(np.int64)
    assert np.abs(rounded).max() <= peak
    return np.column_stack((guide[:, 0], rounded*factor[:, None]))


def score(tables, x):
    unary = tables[:, :81].reshape(-1, 9, 9)
    edges = tables[:, 81:].reshape(-1, 36, 9, 9)
    idx = np.arange(len(x))[:, None]
    a = unary[idx, np.arange(9), x].sum(1)
    b = edges[idx, np.arange(36), x[:, EDGES[0]], x[:, EDGES[1]]].sum(1)
    return a+b


def evaluate(tables, guide, reference, *, aliases=True, uncorrected=False):
    begin = time.perf_counter_ns()
    rows = guided(tables, guide, 4, aliases)
    elapsed = time.perf_counter_ns()-begin
    np.testing.assert_array_equal(rows[:, :30], reference[:, :30])
    report = dict(search_ns=elapsed, nodes=rows[:, 30].tolist())
    if uncorrected:
        # Solve the exact rounded-square objective alone. A label change
        # on an integer tie is different from a strictly worse choice.
        raw = guide_terms(guide)
        unit = guide.copy()
        unit[:, 0] = 1
        other = guided(raw, unit, 4)
        np.testing.assert_array_equal(score(raw, other[:, 21:30]), other[:, 20])
        gap = score(tables, other[:, 21:30])-reference[:, 20]
        assert (gap >= 0).all()
        report.update(gaps=gap.tolist(), changed=int((rows[:, 21:30] != other[:, 21:30]).any(1).sum()))
    return report


def run(archive, dest):
    dest.mkdir(exist_ok=True)
    with np.load(archive, allow_pickle=False) as data:
        raw = data["records"]
        guide = data["guide"]
    assert raw.shape == (33, 3028) and guide.shape == (33, 5257)
    tables = raw[:, :2997].copy()
    reference = raw[:, 2997:]
    settings = [("original", guide), ("no_alias", guide),
                ("coarse", coarsen(guide, 127)), ("diagonal", diagonal_completion(tables))]
    results = {}
    for key, candidate in settings:
        result = evaluate(tables, candidate, reference, aliases=(key != "no_alias"),
                          uncorrected=key in ("original", "coarse"))
        results[key] = result
        print(key, result["search_ns"], sum(result["nodes"]), flush=True)
    (dest/"guides.json").write_text(json.dumps(results, allow_nan=False)+"\n")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:3]))
