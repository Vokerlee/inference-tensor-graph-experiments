"""Audit every sampled 9^9 objective without using the branch-and-bound code."""

import ctypes
import hashlib
from itertools import combinations, product
import json
from pathlib import Path
import sys
import time

import numpy as np
from numpy.ctypeslib import ndpointer


PAIRS = list(combinations(range(9), 2))


def score(data, labels):
    # Direct Python integers, independently of the block representation.
    indices = [9*i+a for i, a in enumerate(labels)]
    indices.extend(81+81*k+9*labels[i]+labels[j] for k, (i, j) in enumerate(PAIRS))
    return sum(int(data[i]) for i in indices)


def blocks(data, radix):
    """E(a,b,c) = P(a,b) + Q(a,c) + R(b,c), with no rounding or shifting."""
    states = np.array(list(product(range(radix), repeat=3)))
    index = states.T
    result = {edge:np.zeros((len(states), len(states)), dtype=np.int64)
              for edge in combinations(range(3), 2)}
    inside = np.zeros((3, len(states)), dtype=np.int64)
    unary = data[:81].reshape(9, 9)
    for i in range(9):
        inside[i//3] += unary[i, index[i%3]]
    for (i, j), table in zip(PAIRS, data[81:].reshape(36, 9, 9), strict=True):
        u, v = i//3, j//3
        if u == v:
            inside[u] += table[index[i%3], index[j%3]]
        else:
            result[u, v] += table[index[i%3, :, None], index[j%3, None, :]]
    result[0, 1] += inside[0][:, None]
    result[0, 1] += inside[1][None, :]
    result[0, 2] += inside[2][None, :]
    return tuple(result.values())


def sweep(kernel, data, radix, expected, threshold):
    values = np.empty(4, dtype=np.int64)
    if kernel(*blocks(data, radix), radix**3, expected, threshold, values):
        raise ValueError("invalid enumeration size or magnitude")
    return [int(x) for x in values]


def verify(kernel, raw):
    data = raw[:2997]
    assert data.dtype == np.int64 and np.max(np.abs(data)) < 10**15
    for off in [2997, 3007, 3017]:
        labels = raw[off+1:off+10].tolist()
        assert all(0 <= x < 9 for x in labels)
        assert score(data, labels) == raw[off]
    claimed, local = int(raw[3017]), int(raw[3007])
    actual, optima, below, equal = sweep(kernel, data, 9, claimed, local)
    assert actual == claimed and optima >= 1 and equal >= 1
    assert (below > 0) == (actual < local)
    assert 0 <= below <= 9**9-equal
    if local == actual:
        assert optima == equal
    else:
        assert optima <= below
    return dict(problem=hashlib.sha256(data.tobytes()).hexdigest(),
                cost=actual, local=local, optima=optima, better=below, tied=equal)


def main(root, name, dest):
    kernel = ctypes.CDLL(str(Path("census.so").resolve())).census
    kernel.argtypes = [ndpointer(np.int64, ndim=2, flags="C_CONTIGUOUS")]*3 + [
        ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ndpointer(np.int64, shape=(4,))]
    kernel.restype = ctypes.c_int
    started = time.monotonic()
    groups = {}
    with np.load(root/"2026-12-27-pbqp-rotations"/name/"probes.npz") as archive:
        for mode in ("intact", "descent", "exact"):
            groups[mode] = archive[mode]
    with np.load(root/"2026-12-27-pbqp-squares"/name/"sample.npz") as archive:
        groups["residual"] = archive["records"]
    results = {}
    for key, rows in groups.items():
        assert rows.shape == (33, 3028)
        # Compare all four counters with direct enumeration on a smaller
        # restriction of one real problem from each source.
        data = rows[0, :2997]
        small = [score(data, x) for x in product(range(3), repeat=9)]
        target, limit = min(small), small[0]
        expected = [target, small.count(target), sum(x < limit for x in small), small.count(limit)]
        assert sweep(kernel, data, 3, target, limit) == expected
        results[key] = [verify(kernel, row) for row in rows]
        print(key, time.monotonic()-started, flush=True)
    dest.mkdir(exist_ok=True)
    record = dict(model=name, seconds=time.monotonic()-started, assignments_per_row=9**9,
                  rows=results)
    (dest/"census.json").write_text(json.dumps(record, allow_nan=False)+"\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
