"""Plan mixed precision in one linear readout using only calibration activations."""

import subprocess

import numpy as np


def quadratic(gram):
    w = 2*gram[1:, 1:]
    u = np.diag(gram)[1:] + 2*gram[0, 1:]
    return np.diag(u) + np.triu(w, 1)


def descent(start, q):
    """Steepest single exchange under an exact A4 count."""
    current = frozenset(start)
    while True:
        candidates = [current] + [current.difference([i]).union([j])
                                  for i in sorted(current) for j in range(32) if j not in current]
        design = np.array([[i in p for i in range(32)] for p in candidates], dtype=np.float64)
        scores = ((design @ q) * design).sum(axis=1)
        if scores.argmin() == 0:
            return sorted(current)
        current = candidates[scores.argmin()]


def solve(program, gram):
    q = quadratic(gram)
    scale = 10**12
    quantized = np.rint(scale*q).astype(np.int64)
    rows = quantized[np.triu_indices(32)].tolist()
    output = subprocess.check_output([program, "--verify-only"], text=True,
                                     input=" ".join(map(str, rows)), timeout=180)
    frontier = {}
    for line in output.splitlines()[1:]:
        b, cost, *other = map(int, line.split())
        sites = [i for i in range(32) if other[i//8] & (1 << (i%8))]
        assert len(sites) == b and cost == int(quantized[np.ix_(sites, sites)].sum())
        frontier[b] = dict(sites=sites, cost=cost, groups=other[4], probes=other[5])
    assert len(frontier) == 33
    return frontier, quantized


def plans(group_cost, frontier, q, count):
    singles = sorted(np.argsort(q.diagonal(), kind="stable")[:count].tolist())
    groups = sorted(np.argsort(group_cost, kind="stable")[:count].tolist())
    result = {"single": singles, "energy": groups,
              "exchange": descent(singles, q), "exact": frontier[count]["sites"]}
    for p in result.values():
        assert len(set(p)) == count and int(q[np.ix_(p, p)].sum()) >= frontier[count]["cost"]
    return result
