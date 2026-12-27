"""Mask-only 2:4 PBQP on contiguous input channels of one convolution."""

import itertools
import time

import numpy as np


# Labels specify the two dropped weights. No retained weight or bias is refitted.
DROP = np.array([[float(i in pair) for i in range(4)]
                 for pair in itertools.combinations(range(4), 2)])
TOL = 1e-14


def solve(gram, weights):
    """Use one row of a convolution, arranged as kernel-height, width, channels."""
    start = time.perf_counter_ns()
    rows = len(weights)//4
    indices = np.arange(rows)
    w = weights.reshape(rows, 4)
    variants = (w[:, None, :]*DROP).reshape(-1, 4)
    h = gram.reshape(rows, 4, rows, 4)
    # Product B H B^T for the sparse block diagonal matrix of deletion vectors B.
    left = np.einsum("iak,ikjl->iajl", variants.reshape(rows, 6, 4), h)
    q = np.einsum("iajl,jbl->iajb", left, variants.reshape(rows, 6, 4))
    q = (q + q.transpose(2, 3, 0, 1))*.5
    unary = np.diagonal(q[indices, :, indices, :], axis1=1, axis2=2).copy()
    q[indices, :, indices, :] = 0.
    q *= 2.
    built = time.perf_counter_ns()-start

    def initial(metric):
        return np.argmin(metric @ DROP.T, axis=1)

    def cost(x):
        return float(unary[indices, x].sum() + q[indices, x][:, indices, x].sum()*.5)

    def local(x, allow_pairs):
        x = x.copy()
        margin = unary + q[indices, x].sum(axis=0)
        sweeps = singles = doubles = 0

        def update(i, a):
            margin[:] += q[i, a] - q[i, x[i]]
            x[i] = a

        while True:
            while True:
                changed = False
                sweeps += 1
                for i in indices:
                    a = int(margin[i].argmin())
                    if margin[i, a] < margin[i, x[i]]-TOL:
                        update(i, a)
                        singles += 1
                        changed = True
                if not changed:
                    break
            if not allow_pairs:
                break
            # A simultaneous replacement adds a mixed finite difference to
            # the two individual cost changes. Keep each unordered pair once.
            single = margin-margin[indices, x, None]
            fixed = q[indices, x]
            both = fixed[:, indices, x]
            change = q - fixed[:, None, :, :] - fixed.transpose(1, 2, 0)[:, :, :, None]
            change += both[:, None, :, None]
            change += single[:, :, None, None] + single[None, None, :, :]
            change[lower[0], :, lower[1], :] = np.inf
            i, a, j, b = np.unravel_index(change.argmin(), change.shape)
            if change[i, a, j, b] >= -TOL:
                break
            old = cost(x)
            predicted = change[i, a, j, b]
            update(i, a)
            update(j, b)
            assert abs(cost(x)-old-predicted) < 1e-11
            doubles += 1
            if doubles > 1000:
                raise RuntimeError("no convergence")
        return x, dict(sweeps=sweeps, singles=singles, doubles=doubles)

    lower = np.tril_indices(rows)
    mag = initial(np.abs(w))
    wanda = initial(np.abs(w)*np.sqrt(gram.diagonal()).reshape(rows, 4))
    starts = {"magnitude": mag, "wanda": wanda, "isolated": unary.argmin(axis=1)}
    result = {}

    def record(key, x, **extra):
        e = (w*DROP[x]).reshape(-1)
        measured = float(e @ gram @ e)
        assert abs(cost(x)-measured) < 1e-11
        result[key] = dict(labels=x.tolist(), cost=measured, **extra)

    for name, labels in starts.items():
        record(name, labels)
    for name, pair in [("single", False), ("pair", True)]:
        start = time.perf_counter_ns()
        runs = [local(x, pair) for x in starts.values()]
        elapsed = time.perf_counter_ns()-start
        row, _ = min(runs, key=lambda val: cost(val[0]))
        record(name, row, solve_ns=elapsed,
               runs=[dict(cost=cost(x), **meta) for x, meta in runs])
    assert result["pair"]["cost"] <= result["single"]["cost"]+1e-11
    return dict(graph_ns=built, plans=result)
