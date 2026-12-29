"""Keep every admissible incumbent filter and certify every necessary replacement.

Input: the tables, blocks and offsets from pbqp_fit.py --save-tables
plus incumbent[C,9] int64 proposal indices in the original site order.
With --check, independently verify a JSON answer in integer arithmetic.
"""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pbqp_fit import build, solve_rows
from pbqp_integer_check import audit_report, evaluate


def threshold(total, reciprocal):
    if type(reciprocal) is not int or not 0 <= reciprocal <= 1_000_000:
        raise ValueError("use zero for exact repair or r in [1,1000000]")
    return total - max(0, total)//(reciprocal+1) if reciprocal else total


def inputs(path):
    with np.load(path, allow_pickle=False) as data:
        arrays = tuple(data[k] for k in ("tables", "blocks", "offsets", "incumbent"))
    n = len(arrays[0])
    if not 1 <= n <= 4096:
        raise ValueError("supply one to 4096 filter graphs")
    for a, shape in zip(arrays, ((n, 2997), (n, 324), (n,), (n, 9)), strict=True):
        if a.dtype != np.int64 or a.shape != shape:
            raise ValueError(f"expected int64 {shape}")
    if np.min(arrays[3]) < 0 or np.max(arrays[3]) >= 9:
        raise ValueError("incumbent labels outside [0,8]")
    return tuple(np.ascontiguousarray(a) for a in arrays)


def repair(solve, graphs, workers, reciprocal):
    tables, blocks, bases, incumbent = graphs
    original = incumbent.tolist()
    old = [d+evaluate(t, x) for t, d, x in zip(tables.tolist(), bases.tolist(), original,
                                                strict=True)]
    limits = [threshold(u, reciprocal) for u in old]
    rows = solve_rows(solve, tables, blocks, bases, workers, reciprocal)
    refine = [i for i, (row, t) in enumerate(zip(rows, limits, strict=True))
              if row["lower_units"] < t <= row["selected_units"]]
    if refine:
        exact = solve_rows(solve, tables[refine], blocks[refine], bases[refine], workers, 0)
        for i, row in zip(refine, exact, strict=True):
            row["expansions"] += rows[i]["expansions"]
            rows[i] = row
    refined = set(refine)
    for i, row in enumerate(rows):
        if row["lower_units"] >= limits[i]:
            row.update(labels=original[i], selected_units=old[i])
        elif row["selected_units"] >= limits[i]:
            raise ArithmeticError("unresolved incumbent")
        row.update(incumbent_units=old[i], threshold_units=limits[i],
                   replaced=row["labels"] != original[i], refined=i in refined)
    return rows


def audit(graphs, rows, reciprocal):
    tables, blocks, bases, incumbent = graphs
    changed = []
    for i, row in enumerate(rows):
        if i >= len(tables):
            raise ValueError("extra report")
        d = int(bases[i])
        check = audit_report(tables[i], blocks[i], d, row, reciprocal)
        start = incumbent[i].tolist()
        u = d + evaluate(tables[i].tolist(), start)
        target = threshold(u, reciprocal)
        differs = row["labels"] != start
        if row["incumbent_units"] != u or row["threshold_units"] != target:
            raise ValueError("incumbent price or threshold differs")
        if row["replaced"] is not differs:
            raise ValueError("incorrect replacement flag")
        if differs:
            if d+check["upper"] >= target:
                raise ValueError("missing witness requiring replacement")
            changed.append(i)
        elif d+check["lower"] < target:
            raise ValueError("uncertified retained assignment")
    if len(rows) != len(tables):
        raise ValueError("incomplete report")
    return dict(filters=len(rows), minimum=len(changed), replaced=changed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--reciprocal", type=int, required=True)
    parser.add_argument("--check", type=Path)
    opts = parser.parse_args()
    graphs = inputs(opts.input)
    if opts.check:
        result = audit(graphs, json.loads(opts.check.read_bytes()), opts.reciprocal)
    else:
        with TemporaryDirectory() as work:
            result = repair(build(work), graphs, opts.workers, opts.reciprocal)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
