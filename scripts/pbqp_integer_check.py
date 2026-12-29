"""Audit one PBQP bound by exact integer elimination, independently of native search.

The problem has nine sites with nine labels each. Label zero is the
reference. Supply the original integer graph, its 324 extra within-site
entries, the selected labels and a claimed integer lower bound. An
exception or exhausted prefix budget is never evidence of optimality.
"""
import argparse
from itertools import combinations, combinations_with_replacement
import json
from pathlib import Path


SIZE = 9
WIDTH = SIZE-1
DIM = SIZE*WIDTH+1


def integer_list(items, length):
    if len(items) != length or not all(type(v) is int for v in items):
        raise ValueError(f"expected {length} Python integers")


def augmented(table, blocks, order, shift):
    """Build M such that [1,x]' M [1,x] equals four times the integer cost."""
    integer_list(table, 2997)
    integer_list(blocks, 324)
    integer_list(order, SIZE)
    if sorted(order) != list(range(SIZE)):
        raise ValueError("invalid permutation")
    m = [[0]*DIM for _ in range(DIM)]
    start = [order.index(i)*WIDTH for i in range(SIZE)]
    within = iter(blocks)
    for i, u in enumerate(start):
        if table[SIZE*i]:
            raise ValueError("reference unary must vanish")
        for a, b in combinations_with_replacement(range(1, SIZE), 2):
            m[u+a][u+b] = m[u+b][u+a] = 2*next(within)
            if a == b:
                m[u+a][u+a] += 4*shift
                m[0][u+a] = m[u+a][0] = 2*table[i*SIZE+a] - m[u+a][u+a]//2
    for j, (u, v) in enumerate(combinations(start, 2)):
        for a in range(SIZE):
            for b in range(SIZE):
                value = table[81*(1+j)+SIZE*a+b]
                if a and b:
                    m[u+a][v+b] = m[v+b][u+a] = 2*value
                elif value:
                    raise ValueError("reference interaction must vanish")
    return m


def eliminate(m):
    """Return one integer numerator and positive denominator for each cut."""
    cuts = [(m, 4)]
    prev = 1
    for size in range(DIM-1, 0, -1):
        pivot = m[size][size]
        if pivot <= 0:
            raise ArithmeticError("nonpositive pivot")
        next_m = [[0]*size for _ in range(size)]
        for i in range(size):
            c = m[i][size]
            for j in range(i+1):
                numerator = pivot*m[i][j] - c*m[j][size]
                q, r = divmod(numerator, prev)
                if r:
                    raise ArithmeticError("inexact division")
                next_m[i][j] = next_m[j][i] = q
        m = next_m
        prev = pivot
        if (size-1) % WIDTH == 0:
            cuts.append((m, 4*prev))
    return list(reversed(cuts))


def evaluate(table, labels):
    integer_list(labels, SIZE)
    if not all(0 <= x < SIZE for x in labels):
        raise ValueError("label outside [0,8]")
    cost = sum(table[SIZE*i+x] for i, x in enumerate(labels))
    for j, (x, y) in enumerate(combinations(labels, 2), 1):
        cost += table[81*j+SIZE*x+y]
    return cost


def verify(table, blocks, order, labels, lower, *, budget=2_000_000, shift=19):
    """Certify lower <= optimum <= cost(labels), or raise on any failure."""
    if type(lower) is not int or type(shift) is not int or shift < 0:
        raise ValueError("an integer threshold and nonnegative integer shift are required")
    matrix = augmented(table, blocks, order, shift)
    upper = evaluate(table, labels)
    if lower > upper:
        raise ValueError("inverted interval")
    cuts = eliminate(matrix)
    expanded = 0

    def visit(depth, active):
        nonlocal expanded
        m, denominator = cuts[depth]
        value = sum(m[i][j] for i in active for j in active)
        # A strictly smaller integer would be at most lower - 1.
        if value > denominator*(lower-1):
            return
        if depth == SIZE:
            raise ValueError(f"improving assignment at coordinates {active[1:]}")
        if expanded >= budget:
            raise RuntimeError("inconclusive: prefix budget exhausted")
        expanded += 1
        visit(depth+1, active)
        for a in range(1, SIZE):
            visit(depth+1, active+(depth*WIDTH+a,))

    visit(0, (0,))
    return dict(lower=lower, upper=upper, expanded=expanded)


def sample():
    import numpy as np
    from pbqp_gram import decode
    from pbqp_order_race import ROOT, volumes

    for name in ("taesd3", "taef1"):
        with np.load(ROOT/name/"sample.npz", allow_pickle=False) as data:
            tables, blocks, targets = (data[key] for key in ("tables", "blocks", "target"))
        if tables.shape != (33, 2997) or targets.shape != (33, 31):
            raise ValueError("incomplete sample")
        # A floating-point hint for the permutation only. All proof
        # operations below use integers from the original three arrays.
        metric, _ = decode(tables, blocks, "blocks")
        orders = np.argsort(-volumes(metric), axis=1, kind="stable")
        counts = []
        rows = zip(tables.tolist(), blocks.tolist(), targets.tolist(), orders.tolist(), strict=True)
        for table, side, row, order in rows:
            result = verify(table, side, order, row[21:30], row[20])
            if result["lower"] != result["upper"]:
                raise ValueError("reported optimum and assignment disagree")
            counts.append(result["expanded"])
        print(name, "certified", len(counts), "expansions", sum(counts), max(counts), flush=True)


def audit_report(cost, blocks, d, report, reciprocal):
    if any(type(report[k]) is not int for k in ("lower_units", "selected_units", "reference_units")):
        raise ValueError("the report must use integer cost units")
    if report["reference_units"] != d:
        raise ValueError("reference offset differs")
    lower = report["lower_units"]-d
    result = verify(cost.tolist(), blocks.tolist(), report["order"], report["labels"], lower)
    upper = result["upper"]
    if d+upper != report["selected_units"]:
        raise ValueError("assignment price differs")
    if reciprocal < 0 or (upper != lower and
                          (not reciprocal or reciprocal*(upper-lower) > max(0, d+lower))):
        raise ValueError("interval does not imply the requested tolerance")
    return result


def audit_input(path, answer, reciprocal):
    import numpy as np
    from pbqp_fit import encode

    report = json.loads(answer.read_bytes())
    with np.load(path, allow_pickle=False) as data:
        if isinstance(report, list):
            costs, blocks, bases = (data[key] for key in ("tables", "blocks", "offsets"))
            if not report or bases.shape != (len(report),) or bases.dtype != np.int64:
                raise ValueError("expected one integer reference per reported channel")
            rows = zip(costs, blocks, bases.tolist(), report, strict=True)
            result = [audit_report(c, b, d, r, reciprocal) for c, b, d, r in rows]
        else:
            if any(np.iscomplexobj(data[k]) for k in ("residual", "changes")):
                raise ValueError("real residuals required")
            cost, blocks, offset = encode(*(np.ascontiguousarray(data[k], dtype=np.float64)
                                           for k in ("residual", "changes")))
            result = audit_report(cost, blocks, int(offset[0]), report, reciprocal)
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--answer", type=Path)
    parser.add_argument("--reciprocal", type=int, default=0)
    args = parser.parse_args()
    if args.input is None and args.answer is None:
        sample()
    elif args.input and args.answer:
        audit_input(args.input, args.answer, args.reciprocal)
    else:
        parser.error("supply both --input and --answer")
