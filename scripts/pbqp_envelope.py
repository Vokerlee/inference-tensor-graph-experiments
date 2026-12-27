"""Independently verify every recorded integer minimum by volume profiles."""

import argparse
import hashlib
import io
import itertools
import json
import math
from pathlib import Path
import subprocess
import time

import numpy as np


def coefficients(source, levels):
    """Build symmetric edge and vertex tables without using solver code."""
    gram = source["gram"]
    weights = np.array(source["weights"], dtype=np.int64)
    size = len(weights)
    local = np.zeros((size, levels), dtype=np.int64)
    edges = np.zeros((size, levels, size, levels), dtype=np.int64)
    raw = [(i, a, i+1+(size if a == 1 and levels == 3 else 0))
           for i in range(size) for a in range(1, levels)]
    for i, a, u in raw:
        local[i, a] = round(1e12*(gram[u][u]+2*gram[0][u]))
        for j, b, v in raw:
            if i < j:
                edges[i, a, j, b] = edges[j, b, i, a] = round(2e12*gram[u][v])
    assert np.abs(local).max() < 10**12 and np.abs(edges).max() < 10**12
    return weights, local, edges


def score(labels, local, edges):
    result = np.zeros(len(labels), dtype=np.int64)
    for i, a in enumerate(labels.T):
        result += local[i, a]
        for j in range(i):
            result += edges[i, a, j, labels[:, j]]
    return result


def surviving(weights, local, edges, group):
    """Materialize EVERY local assignment before checking all two-site moves."""
    levels = local.shape[1]
    sites = np.flatnonzero(weights == group)
    assert 1 <= len(sites) <= 9
    labels = np.indices((levels,)*len(sites), dtype=np.int64).reshape(len(sites), -1).T
    outside = np.flatnonzero(weights != group)
    # Index of each assignment in lexicographic order, also for the alternatives.
    powers = levels**np.arange(len(sites)-1, -1, -1)
    assert np.array_equal(labels @ powers, np.arange(len(labels)))
    costs = score(labels, local[sites], edges[sites][:, :, sites, :])
    reject = np.zeros(len(labels), dtype=bool)
    for r, s in itertools.combinations(range(len(sites)), 2):
        i, j = sites[r], sites[s]
        for shift in range(1, levels):
            left = np.flatnonzero((labels[:, r] < levels-shift) & (labels[:, s] >= shift))
            right = left + shift*(powers[r]-powers[s])
            # Compare both orientations. Exact internal difference plus the
            # independent extreme at each site outside this group.
            for a, b in set(map(tuple, labels[left][:, [r, s]].tolist())):
                at = (labels[left, r] == a) & (labels[left, s] == b)
                delta = (edges[i, a+shift]-edges[i, a]+edges[j, b-shift]-edges[j, b])[outside]
                change = costs[right[at]]-costs[left[at]]
                reject[left[at]] |= change + delta.max(axis=1).sum() < 0
                reject[right[at]] |= change + delta.min(axis=1).sum() > 0
    return sites, labels[~reject], costs[~reject]


def prepare(model, curves, levels):
    weights, local, edges = coefficients(model, levels)
    plans = curves[str(levels)]["plans"]
    budgets = np.arange(1+weights.sum()*(levels-1))
    labels = np.array([plans[str(b)]["choices"] for b in budgets], dtype=np.int64)
    assert 0 <= labels.min() <= labels.max() < levels
    assert np.array_equal(labels @ weights, budgets)
    claims = np.array([plans[str(b)]["cost"] for b in budgets], dtype=np.int64)
    assert np.array_equal(score(labels, local, edges), claims)
    groups = [surviving(weights, local, edges, w) for w in sorted(set(weights), reverse=True)]
    assert len(groups) <= 6

    def encode(*values):
        return np.array(values, dtype="<i8").tobytes()

    stream = io.BytesIO()
    stream.write(encode(len(groups), len(claims)))
    sizes = []
    for sites, options, costs in groups:
        size = len(options)
        counts = options.sum(axis=1)
        assert np.array_equal(np.unique(counts), np.arange(len(sites)*(levels-1)+1))
        stream.write(encode(size, weights[sites[0]]))
        stream.write(encode(*counts))
        stream.write(encode(*costs))
        sizes.append(size)
    for (ii, xx, _), (jj, yy, _) in itertools.combinations(groups, 2):
        # Summing the cross interactions as a product of indicator matrices
        # makes this implementation independent of the mask-table builder.
        p = np.eye(levels, dtype=np.int64)
        x = p[xx].reshape(len(xx), -1)
        y = p[yy].reshape(len(yy), -1)
        w = edges[ii][:, :, jj, :].reshape(x.shape[1], y.shape[1])
        stream.write((x @ w @ y.T).astype("<i8").tobytes())
    return stream.getvalue(), claims, sizes, groups, (weights, local, edges)


def check(program, data, claims, groups, problem, corrupt):
    ceiling = claims.copy()
    if corrupt:
        ceiling[len(claims)//2] += 1
    inp = data + ceiling.astype("<i8").tobytes()
    start = time.perf_counter_ns()
    run = subprocess.run([program], input=inp, capture_output=True, timeout=100, check=True)
    elapsed = time.perf_counter_ns()-start
    result = json.loads(run.stdout)
    assert result["improved"] == corrupt, result
    if corrupt:
        weights, local, edges = problem
        labels = np.zeros(len(weights), dtype=np.int64)
        for k, (sites, options, _) in zip(result["assignment"], groups, strict=True):
            labels[sites] = options[k]
        target = len(claims)//2
        value = int(score(labels[None, :], local, edges)[0])
        assert int(labels @ weights) == target and value < ceiling[target]
        assert value == result["cost"] == claims[target]
        result.update(choices=labels.tolist(), volume=target)
    else:
        profiles = math.prod(len(set(options.sum(axis=1))) for _, options, _ in groups)
        assert result["profiles"] == profiles
    return dict(result, elapsed_ns=elapsed, sha256=hashlib.sha256(inp).hexdigest())


def main(program, root, dest):
    dest.mkdir(exist_ok=True)
    for name in ("taesd3", "taef1", "taeqi2_1", "taesana"):
        source = json.loads((root / "2026-12-27-pbqp-sat/capture" / (name+".json")).read_text())
        curves = json.loads((root / "2026-12-27-pbqp-groups/indexed" / (name+".json")).read_text())
        for levels in (2, 3):
            start = time.perf_counter_ns()
            data, claims, sizes, groups, problem = prepare(source, curves, levels)
            record = dict(model=name, levels=levels, sizes=sizes, budgets=len(claims),
                          build_ns=time.perf_counter_ns()-start)
            print(name, levels, sizes, "checking", flush=True)
            record["verification"] = check(program, data, claims, groups, problem, False)
            record["negative_control"] = check(program, data, claims, groups, problem, True)
            print(record["verification"], flush=True)
            (dest / f"{name}-{levels}.json").write_text(json.dumps(record, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    main(args.program.resolve(), args.root, args.dest)
