"""Store the missing diagonal Gram blocks for a PBQP graph, not its Cholesky factor.

Run with a compiled orders.so and an archived sample.npz. The four search
variants always use the physical order, including the unrounded control.
Only the information used to construct the search bound changes.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from pbqp_pivot import kernel


SITES, WIDTH, LABELS = 9, 8, 9
SIZE = SITES*WIDTH
PAIR = np.triu_indices(SITES, 1)
TRIANGLE = np.triu_indices(WIDTH)
SITE = np.arange(SITES)


def encode(metric):
    """Integer upper triangles of 2G, with G in objective units."""
    blocks = metric.reshape(-1, SITES, WIDTH, SITES, WIDTH).transpose(0, 1, 3, 2, 4)
    diagonal = blocks[:, SITE, SITE]
    values = np.rint(2*diagonal[:, :, *TRIANGLE])
    assert np.isfinite(values).all() and np.abs(values).max() < 2**52
    return values.astype(np.int64).reshape(len(metric), -1)


def decode(tables, metadata, mode):
    """Recover G and h in x'Gx + 2h'x. Each nonreference label has a coordinate."""
    n = len(tables)
    unary = tables[:, :81].reshape(n, SITES, LABELS)
    pairs = tables[:, 81:].reshape(n, 36, LABELS, LABELS)
    assert np.all(unary[:, :, 0] == 0)
    assert np.all(pairs[:, :, :, 0] == 0) and np.all(pairs[:, :, 0, :] == 0)
    blocks = np.zeros((n, SITES, SITES, WIDTH, WIDTH))
    cross = pairs[:, :, 1:, 1:]/2
    blocks[:, *PAIR] = cross
    blocks[:, PAIR[1], PAIR[0]] = cross.swapaxes(-1, -2)
    if mode == "svd":
        # Each pair contributes a positive semidefinite 16x16 matrix.
        # Its off-diagonal block is U diag(s) V^T.
        left, singular, right = np.linalg.svd(cross, full_matrices=False)
        outer = (left*singular[:, :, None, :]) @ left.swapaxes(-1, -2)
        inner = right.swapaxes(-1, -2) @ (right*singular[..., None])
        for k, (i, j) in enumerate(zip(*PAIR, strict=True)):
            blocks[:, i, i] += outer[:, k]
            blocks[:, j, j] += inner[:, k]
    elif mode == "blocks":
        within = np.empty((n, SITES, WIDTH, WIDTH))
        within[:, :, *TRIANGLE] = metadata.reshape(n, SITES, -1)/2
        within[:, :, TRIANGLE[1], TRIANGLE[0]] = metadata.reshape(n, SITES, -1)/2
        blocks[:, SITE, SITE] = within
    elif mode not in ("uniform", "norms"):
        raise ValueError(mode)
    metric = blocks.transpose(0, 1, 3, 2, 4).reshape(n, SIZE, SIZE)
    if mode in ("uniform", "norms"):
        rows = np.arange(SIZE)
        if mode == "norms":
            metric[:, rows, rows] = metadata/2
        shift = np.maximum(0, -np.linalg.eigvalsh(metric)[:, 0])
        metric[:, rows, rows] += shift[:, None]
    field = (unary[:, :, 1:].reshape(n, SIZE)-metric.diagonal(axis1=1, axis2=2))/2
    return metric, field


def triangular(tables, metric, field):
    """Allow 72 quarter-unit row errors when reconstructing the Gram matrix."""
    n = len(tables)
    diag = np.arange(SIZE)
    guard = np.maximum(19., metric[:, diag, diag].max(1)*1e-8)
    metric[:, diag, diag] += guard[:, None]
    upper = np.linalg.cholesky(metric[:, ::-1, ::-1])[:, ::-1, ::-1]
    center = np.linalg.solve(upper, field[..., None])
    # A completion can put the field near a null direction. Increase
    # only failed shifts. ||p||^2 = h^T (G + tI)^(-1) h <= ||h||^2/t.
    oversized = np.max(np.abs(center), axis=(1, 2)) > 4999999
    if oversized.any():
        extra = 1+np.sum((field[oversized]/4999000)**2, axis=1)
        metric[oversized] += extra[:, None, None]*np.eye(SIZE)
        upper[oversized] = np.linalg.cholesky(metric[oversized, ::-1, ::-1])[:, ::-1, ::-1]
        center[oversized] = np.linalg.solve(upper[oversized], field[oversized, :, None])
    values = np.column_stack((center[:, :, 0], upper.reshape(n, -1)))
    peak = np.maximum(np.abs(values).max(1), 1)
    cap = np.minimum(4999999/peak, np.sqrt(1e15/np.maximum(np.abs(tables).max(1), 1)))
    if not np.all(np.isfinite(cap)) or cap.min() < 1:
        raise ValueError("metric exceeds integer guide limits")
    multiplier = 2**np.floor(np.log2(np.minimum(cap, 1024))).astype(np.int64)
    rounded = np.rint(values*multiplier[:, None]).astype(np.int64)
    return np.column_stack((multiplier**2, rounded)), int(oversized.sum())


def solve(tables, guides):
    n = len(tables)
    index = np.broadcast_to(np.arange(SITES), (n, SITES)).copy()
    output = np.empty((n, 31), np.int64)
    data = tables, guides, index, output
    assert all(x.dtype == np.int64 and x.flags.c_contiguous for x in data)
    assert tables.shape == (n, 2997) and guides.shape == (n, 5257)
    if kernel()(*(x.ctypes.data for x in data), n, 4):
        raise ValueError("invalid input to physical-order search")
    return output


def compare(path):
    with np.load(path, allow_pickle=False) as data:
        tables = np.ascontiguousarray(data["tables"])
        metadata = data["blocks"]
        expected = data["target"]
    assert metadata.shape == (len(tables), 324)
    assert expected.shape == (len(tables), 31)
    norms = metadata.reshape(-1, SITES, 36)[:, :, TRIANGLE[0] == TRIANGLE[1]]
    payloads = {"blocks": metadata, "norms": norms.reshape(len(tables), SIZE),
                "svd": None, "uniform": None}
    report = {"original": dict(nodes=expected[:, 30].tolist())}
    print(path, "original", sum(report["original"]["nodes"]), flush=True)
    for mode, payload in payloads.items():
        start = time.perf_counter_ns()
        metric, field = decode(tables, payload, mode)
        guide, shifted = triangular(tables, metric, field)
        ready = time.perf_counter_ns()
        result = solve(tables, guide)
        end = time.perf_counter_ns()
        np.testing.assert_array_equal(result[:, :30], expected[:, :30])
        nodes = result[:, 30].tolist()
        report[mode] = dict(nodes=nodes, shifted=shifted, setup_ns=ready-start, search_ns=end-ready)
        print(path, mode, sum(nodes), max(nodes), (end-ready)/1e9, flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    args.report.write_text(json.dumps(compare(args.sample), indent=2)+"\n")
