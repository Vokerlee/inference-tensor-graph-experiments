"""Can one residual order compete with ideal races of fixed orders?

Measure expansions, not time. A race completes at the earliest proof.
Static schedules may be selected in hindsight over the entire sample.
The fixed-order library and hint rule never depend on observed work.
"""

from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

from pbqp_gram import decode, solve, triangular
from pbqp_pivot import kernel


ROOT = Path("reports/statistics/2026-12-28-pbqp-geometry/compact")
SITES = np.arange(9)
BIT_WIDTH = 8


def library():
    """Nine cyclic orders each way, then fourteen distinct seeded permutations."""
    orders = [tuple((a+d*SITES) % 9) for d in (1, -1) for a in range(9)]
    rng = np.random.default_rng(4137)
    while len(orders) < 32:
        order = tuple(rng.permutation(SITES))
        if order not in orders:
            orders.append(order)
    return np.array(orders, dtype=np.int64)


def volumes(metric):
    """Use objective units, so the floor of 1e-18 becomes 1e-6."""
    n = len(metric)
    gram = np.zeros((n, 9, 9, 9))
    gram[:, :, 1:, 1:] = metric.reshape(n, 9, 8, 9, 8).transpose(0, 1, 3, 2, 4)[:, SITES, SITES]
    center = np.eye(9)-np.ones((9, 9))/9
    gram = center@gram@center
    scale = np.maximum(1e-6, np.trace(gram, axis1=2, axis2=3).mean(axis=1)/9)
    sign, score = np.linalg.slogdet(np.eye(9)+gram/scale[:, None, None, None])
    assert np.all(sign > 0) and np.isfinite(score).all()
    return score


def run(table, metric, field, order, target):
    rows = len(table)
    indices = np.arange(rows)
    order = np.ascontiguousarray(order, dtype=np.int64)
    coords = (order[:, :, None]*BIT_WIDTH+np.arange(BIT_WIDTH)).reshape(rows, -1)
    g = metric[indices[:, None, None], coords[:, :, None], coords[:, None, :]]
    h = field[indices[:, None], coords]
    guide, _ = triangular(table, g, h)
    out = np.empty((rows, 31), np.int64)
    args = table, guide, order, out
    assert all(x.dtype == np.int64 and x.flags.c_contiguous for x in args)
    if kernel()(*(x.ctypes.data for x in args), rows, 4):
        raise ValueError("invalid graph or order")
    np.testing.assert_array_equal(out[:, :30], target[:, :30])
    return out[:, 30]


def record(table, packet, target, fixed):
    metric, field = decode(table, packet, "blocks")
    score = volumes(metric)
    dynamic = np.argsort(-score, axis=1, kind="stable")
    counts = run(table, metric, field, dynamic, target)
    # Negative control: same empirical orders, cyclically mismatched to graphs.
    shifted = run(table, metric, field, np.roll(dynamic, 1, axis=0), target)
    raw = []
    for order in fixed:
        batch = np.broadcast_to(order, (len(table), 9))
        raw.append(run(table, metric, field, batch, target).tolist())
    # Choose one entry from the same library by descending positional weights.
    # This sees the volume score only, never actual expansion counts.
    index = np.argmax(score[:, fixed] @ np.arange(9, 0, -1, dtype=float), axis=1)
    return dict(counts=raw, order=dynamic.tolist(), volume=counts.tolist(),
                mismatched=shifted.tolist(), hint=index.tolist())


def compare(records):
    work = np.concatenate([r["counts"] for r in records], axis=1)
    volume = np.concatenate([r["volume"] for r in records])
    shifted = np.concatenate([r["mismatched"] for r in records])
    hints = np.concatenate([r["hint"] for r in records])
    hint = work[hints, np.arange(len(hints))]
    assert work.shape == (32, len(volume))
    trials = {"physical": work[0], "best_per_graph": work.min(axis=0),
              "volume": volume, "mismatched": shifted, "five_bits": hint}
    winners = {}
    for p in (1, 2, 4):
        best = None
        for indices in combinations(range(len(work)), p):
            values = np.minimum.reduce([work[i] for i in indices])
            key = int(values.sum()), indices
            if best is None or key < best:
                best = key
                trials[str(p)] = values
                winners[str(p)] = indices
    report = {}
    for key, values in trials.items():
        report[key] = dict(total=int(values.sum()), largest=int(values.max()),
                           smaller=int((values < volume).sum()),
                           larger=int((values > volume).sum()))
        print(key, report[key], flush=True)
    return dict(summary=report, fixed=winners)


def main(model):
    path = ROOT/model/"sample.npz"
    with np.load(path, allow_pickle=False) as data:
        table = np.ascontiguousarray(data["tables"])
        packet, target = data["blocks"], data["target"]
    fixed = library()
    records = [record(table, packet, target, fixed)]
    assert records[0]["counts"][0] == solve(table, triangular(table, *decode(
        table, packet, "blocks"))[0])[:, 30].tolist()
    report = dict(model=model, sample=sha256(path.read_bytes()).hexdigest(),
                  library=fixed.tolist(), records=records, **compare(records))
    Path("race.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main(sys.argv[1])
