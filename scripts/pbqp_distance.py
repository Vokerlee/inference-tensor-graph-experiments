"""What is the smallest simultaneous change that beats a pairwise local minimum?"""

import ctypes
import hashlib
from itertools import combinations, product
import json
from pathlib import Path
import sys

import numpy as np
from numpy.ctypeslib import ndpointer

from pbqp_census import blocks, score


def change(data, start, end):
    """Marginal costs in the full original context, indexed from zero."""
    sites = [i for i in range(9) if end[i] != start[i]]
    reference = score(data, start)

    def gain(selected):
        x = list(start)
        for i in selected:
            x[i] = end[i]
        return score(data, x)-reference

    unary = {i:gain([i]) for i in sites}
    edges = [(i, j, gain([i, j])-unary[i]-unary[j]) for i, j in combinations(sites, 2)]
    net = gain(sites)
    assert sum(unary.values())+sum(c for _, _, c in edges) == net < 0
    return dict(after=end, changes=sites, unary=unary, edges=edges, net=net)


def nearest(data, start, cost, optimum):
    # Score the whole space by block sums. Only inspect the labels of
    # improvements. Order witnesses by distance, objective and then labels.
    ab, ac, bc = blocks(data, 9)
    triples = list(product(range(9), repeat=3))
    best = None
    least = cost
    hist = [0]*10
    for i, left in enumerate(triples):
        values = ab[i, :, None]+ac[i, None, :]+bc
        rows, cols = np.nonzero(values < cost)
        for j, k in zip(rows, cols):
            end = list(left+triples[j]+triples[k])
            distance = sum(a != b for a, b in zip(start, end))
            value = int(values[j, k])
            assert score(data, end) == value
            hist[distance] += 1
            item = distance, value, end
            if best is None or item < best:
                best = item
            least = min(least, value)
    assert least == optimum and best[0] >= 3
    return dict(counts=hist, **change(data, start, best[2]))


def main(root, name, dest):
    kernel = ctypes.CDLL(str(Path("orders.so").resolve())).replay_orders
    kernel.argtypes = [ndpointer(np.int64, ndim=2, flags="C_CONTIGUOUS")]*2+[ctypes.c_int]*3
    kernel.restype = ctypes.c_int
    groups = {}
    with np.load(root/"2026-12-27-pbqp-rotations"/name/"probes.npz") as data:
        for mode in ("intact", "descent", "exact"):
            groups[mode] = data[mode]
    with np.load(root/"2026-12-27-pbqp-squares"/name/"sample.npz") as data:
        groups["residual"] = data["records"]
    counts = json.loads((root/"2026-12-27-pbqp-census"/name/"census.json").read_text())
    seen = {}
    for key, raw in groups.items():
        tables = np.ascontiguousarray(raw[:, :2997])
        result = np.empty((33, 31), np.int64)
        if kernel(tables, result, 33, 5, 4):
            raise ValueError("invalid input for pair exchange")
        for index, (data, row) in enumerate(zip(tables, result, strict=True)):
            oracle = counts["rows"][key][index]
            digest = hashlib.sha256(data.tobytes()).hexdigest()
            assert digest == oracle["problem"] and int(row[10]) == oracle["local"]
            cost = int(row[20])
            start = row[21:30].tolist()
            assert score(data, start) == cost and oracle["cost"] <= cost <= oracle["local"]
            if digest in seen:
                assert seen[digest]["before"] == start
                continue
            record = dict(trajectory=key, layer=index, output=(23*index)%64, before=start,
                          local=oracle["local"], pair=cost, optimum=oracle["cost"])
            if cost > oracle["cost"]:
                record["witness"] = nearest(data, start, cost, oracle["cost"])
                assert sum(record["witness"]["counts"]) <= oracle["better"]
            seen[digest] = record
    dest.mkdir(exist_ok=True)
    (dest/"distances.json").write_text(json.dumps(seen, allow_nan=False)+"\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
