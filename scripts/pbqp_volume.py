"""Choose an exact PBQP traversal by the volume of each label cloud."""

import ctypes
from functools import lru_cache
from pathlib import Path

import numpy as np

from pbqp_recombine import ROWS
from pbqp_squares import factor, geometry


def permutation(metric, ordering):
    """Use one scale for the nine clouds of each graph, before damping."""
    if ordering == "fixed":
        return np.broadcast_to(np.arange(9), (ROWS, 9)).copy()
    tap = np.arange(9)
    blocks = metric.reshape(ROWS, 9, 8, 9, 8).transpose(0, 1, 3, 2, 4)
    gram = np.zeros((ROWS, 9, 9, 9))
    gram[:, :, 1:, 1:] = blocks[:, tap, tap]
    mean = gram.mean(axis=3, keepdims=True)
    gram -= mean
    gram -= mean.swapaxes(2, 3)
    gram += mean.mean(axis=2, keepdims=True)
    trace = np.trace(gram, axis1=2, axis2=3)
    if ordering == "volume":
        scale = np.maximum(1e-18, trace.mean(axis=1)/9)
        sign, score = np.linalg.slogdet(np.eye(9) + gram/scale[:, None, None, None])
        if not np.all(sign > 0) or not np.isfinite(score).all():
            raise ValueError("invalid regularized label metric")
    elif ordering == "spread":
        score = trace
    else:
        raise ValueError(ordering)
    return np.argsort(-score, axis=1, kind="stable").astype(np.int64)


def build(codes, steps, gram, cross, tables, ordering):
    metric, field = geometry(codes, steps, gram, cross)
    order = permutation(metric, ordering)
    if ordering != "fixed":
        cols = (order[:, :, None]*8 + np.arange(8)).reshape(ROWS, -1)
        batch = np.arange(ROWS)
        metric = metric[batch[:, None, None], cols[:, :, None], cols[:, None, :]]
        field = field[batch[:, None], cols]
    return factor(metric, field, tables), order


@lru_cache(maxsize=1)
def kernel():
    solve = ctypes.CDLL(str(Path("orders.so").resolve())).solve_pivot
    solve.restype = ctypes.c_int
    solve.argtypes = [ctypes.c_void_p]*4 + [ctypes.c_int]*2
    return solve


def run(tables, guide, order, workers):
    out = np.empty((ROWS, 31), np.int64)
    assert tables.shape == (ROWS, 2997) and guide.shape == (ROWS, 5257)
    assert order.shape == (ROWS, 9)
    args = tables, guide, order, out
    assert all(x.dtype == np.int64 and x.flags.c_contiguous for x in args)
    if kernel()(*(x.ctypes.data for x in args), ROWS, workers):
        raise ValueError("invalid ordered search")
    return out
