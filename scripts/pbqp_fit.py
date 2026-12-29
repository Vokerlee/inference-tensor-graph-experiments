"""Fit nine-site squared residuals with an exact or relative certificate.

Input .npz fields are residual[P] and changes[9,8,P]. At a site, 0
leaves the residual unchanged and choice k adds changes[site,k-1].
Units are prediction values, without division by the sample count.
Layer mode takes patches[P,9,64], targets[P,C] and weights[C,9,9,64].
Use trusted finite arrays.
"""

import argparse
import ctypes
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np


UNIT = 10**12
SITES = 9
WIDTH = 8


def integer(x, cap=10**15):
    rounded = np.rint(UNIT*np.asarray(x, dtype=np.float64))
    if not np.isfinite(rounded).all() or np.max(np.abs(rounded)) > cap:
        raise ValueError("outside supported integer range, rescale all residuals together")
    return np.ascontiguousarray(rounded, dtype=np.int64)


def encode(residual, changes):
    n = len(residual)
    if n < 1 or residual.shape != (n,) or changes.shape != (9, 8, n):
        raise ValueError("expected residual[P], changes[9,8,P] with P positive")
    d = changes.reshape(72, n)
    g = (d @ d.T) / n
    h = (d @ residual) / n
    c = np.zeros((9, 9))
    c[:, 1:] = (np.diag(g) + 2*h).reshape(9, 8)
    pairs = np.zeros((36, 9, 9))
    blocks = g.reshape(9, 8, 9, 8).transpose(0, 2, 1, 3)
    pairs[:, 1:, 1:] = 2*blocks[np.triu_indices(9, 1)]
    self_cost = blocks[np.arange(9), np.arange(9)]
    payload = 2*self_cost[:, *np.triu_indices(8)]
    return (integer(np.r_[c.ravel(), pairs.ravel()]), integer(payload.ravel()),
            integer([residual @ residual / n], 10**18))


def build(directory):
    source = Path(__file__).with_name("pbqp_compact.cpp").resolve()
    library = Path(directory)/"fit.so"
    subprocess.run(["g++", "-std=c++20", "-O3", "-fopenmp", "-ffp-contract=off",
                    "-fPIC", "-shared", str(source), "-o", str(library)], check=True)
    solve = ctypes.CDLL(str(library)).solve_compact
    solve.argtypes = [ctypes.c_void_p]*5 + [ctypes.c_int]*3
    solve.restype = ctypes.c_int
    return solve


def report(costs, offset, order, out, reciprocal):
    choices = out[21:30].tolist()
    d, lo, hi = int(offset), int(out[31]), int(out[20])
    # Reprice directly from the integer tables without the search guide.
    c, pairs = costs[:81].reshape(9, 9), costs[81:].reshape(36, 9, 9)
    i, j = np.triu_indices(9, 1)
    x = np.asarray(choices)
    score = c[np.arange(9), x].sum() + pairs[np.arange(36), x[i], x[j]].sum()
    if score != hi or lo > hi:
        raise ArithmeticError("the returned integer assignment failed direct pricing")
    if lo != hi and (not reciprocal or reciprocal*(hi-lo) > max(0, d+lo)):
        raise ArithmeticError("the returned interval does not meet the requested tolerance")
    return dict(order=order.tolist(), labels=choices, expansions=int(out[30]),
                reference_units=d, lower_units=d+lo, selected_units=d+hi,
                unit=1/UNIT)


def solve_rows(solve, costs, blocks, offsets, workers, reciprocal):
    """Submit a contiguous set of independent integer graphs in one call."""
    if type(reciprocal) is not int or not 0 <= reciprocal <= 1000000:
        raise ValueError("reciprocal must be an integer from 0 to 1000000")
    count = len(costs)
    if type(workers) is not int or not 1 <= workers <= 4 or not 1 <= count <= 4096:
        raise ValueError("expected 1 to 4 workers and 1 to 4096 filters")
    for a, shape, limit in ((costs, (count, 2997), 10**15),
                            (blocks, (count, 324), 10**15),
                            (offsets, (count,), 10**18)):
        if a.dtype != np.int64 or not a.flags.c_contiguous or a.shape != shape:
            raise ValueError(f"expected a contiguous int64 array of shape {shape}")
        if a.min() < -limit or a.max() > limit:
            raise ValueError("unsupported integer range")
    orders = np.empty((count, 9), np.int64)
    results = np.empty((count, 33), np.int64)
    fields = costs, blocks, offsets, orders, results
    if solve(*(a.ctypes.data for a in fields), count, workers, reciprocal):
        raise ValueError("unsupported scale or factor, no certificate returned")
    return [report(c, d, order, out, reciprocal)
            for c, d, order, out in zip(costs, offsets, orders, results, strict=True)]


def fit(solve, residual, changes, reciprocal):
    if np.iscomplexobj(residual) or np.iscomplexobj(changes):
        raise ValueError("the objective requires real-valued arrays")
    residual = np.ascontiguousarray(residual, dtype=np.float64)
    changes = np.ascontiguousarray(changes, dtype=np.float64)
    costs, payload, offset = encode(residual, changes)
    row, = solve_rows(solve, costs[None], payload[None], offset, 1, reciprocal)
    final = residual.copy()
    for site, k in enumerate(row["labels"]):
        if k:
            final += changes[site, k-1]
    row["direct_mse"] = float(final @ final / len(final))
    return row


def fit_layer(solve, patches, targets, weights, workers, reciprocal, save=None):
    """Use one set of patches and a separate menu per output channel."""
    if any(np.iscomplexobj(a) for a in (patches, targets, weights)):
        raise ValueError("expected real arrays")
    x, y, w = (np.asarray(a, dtype=np.float64) for a in (patches, targets, weights))
    if x.ndim != 3 or x.shape[1:] != (9, 64) or not len(x):
        raise ValueError("expected patches[P,9,64] with at least one patch")
    if y.ndim != 2 or len(y) != len(x) or not 1 <= y.shape[1] <= 4096:
        raise ValueError("expected targets[P,C] with 1 to 4096 channels")
    n = y.shape[1]
    if w.shape != (n, 9, 9, 64):
        raise ValueError("expected weights[C,9,9,64]")
    costs = np.empty((n, 2997), dtype=np.int64)
    blocks = np.empty((n, 324), dtype=np.int64)
    offsets = np.empty(n, dtype=np.int64)
    for i in range(n):
        # Keep the temporary 72-by-P matrix for only one channel.
        costs[i], blocks[i], base = encode(**prepare(x, y[:, i], w[i]))
        offsets[i] = base[0]
    rows = solve_rows(solve, costs, blocks, offsets, workers, reciprocal)
    for i, row in enumerate(rows):
        selected = w[i, np.arange(9), row["labels"]]
        error = np.einsum("pic,ic->p", x, selected)-y[:, i]
        row["direct_mse"] = float(error @ error / len(error))
    if save is not None:
        with Path(save).open("xb") as stream:
            np.savez_compressed(stream, tables=costs, blocks=blocks, offsets=offsets)
    return rows


def prepare(x, target, weights):
    """Return additive errors for one convolution output, without a bias."""
    if any(np.iscomplexobj(a) for a in (x, target, weights)):
        raise ValueError("the convolution requires real arrays")
    x, target, weights = (np.asarray(a, dtype=np.float64) for a in (x, target, weights))
    if target.ndim != 1 or x.shape != (len(target), 9, 64) or weights.shape != (9, 9, 64):
        raise ValueError("expected patches[P,9,64], target[P] and weights[9,9,64]")
    residual = np.einsum("pic,ic->p", x, weights[:, 0]) - target
    changes = np.einsum("pic,iac->iap", x, weights[:, 1:] - weights[:, :1])
    return dict(residual=residual, changes=changes)


def example():
    # Three nontrivial alternatives per site (including the origin).
    # All sites interact through the tenth residual component.
    residual = np.array([3, -2, 1, -3, 0, 2, 1, -1, 2, 5], dtype=float) / 8
    changes = np.zeros((9, 8, 10))
    for j in range(9):
        changes[j, :, j] = np.tile([0.25, -0.25], 4)
        changes[j, :, -1] = np.tile([0.125, -0.125], 4)
    return residual, changes


def check(solve):
    residual, changes = example()
    exact = fit(solve, residual, changes, 0)
    approx = fit(solve, residual, changes, 100)
    x = np.indices((3,)*9).reshape(9, -1)
    errors = np.tile(residual, (x.shape[1], 1))
    for j in range(9):
        errors += changes[j, x[j]-1] * (x[j] > 0)[:, None]
    # The binary fractions and ten residual components give integral
    # table entries in these units. All other labels are repeats.
    optimum = round(np.square(errors).mean(axis=1).min()*UNIT)
    assert exact["lower_units"] == exact["selected_units"] == optimum
    assert approx["lower_units"] <= optimum <= approx["selected_units"]
    assert 100*(approx["selected_units"]-optimum) <= optimum
    assert round(exact["direct_mse"]*UNIT) == optimum
    # Recreate the same joint error through a convolution-shaped input.
    x = np.zeros((10, 9, 64))
    x[np.arange(9), np.arange(9), 0] = 1
    x[9, :, 0] = .5
    weights = np.zeros((9, 9, 64))
    weights[:, 1:, 0] = np.tile([.25, -.25], 4)
    data = prepare(x, -residual, weights)
    np.testing.assert_array_equal(data["residual"], residual)
    np.testing.assert_array_equal(data["changes"], changes)
    prediction = np.einsum("pic,ic->p", x, weights[np.arange(9), approx["labels"]])
    assert np.mean((prediction+residual)**2) == approx["direct_mse"]
    zero = fit(solve, np.zeros(2), np.zeros((9, 8, 2)), 100)
    assert zero["lower_units"] == zero["selected_units"] == 0
    print(json.dumps(dict(exact=exact, one_percent=approx), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path)
    parser.add_argument("--reciprocal", type=int, default=0,
                        help="0 for exact, r>0 for at most 1/r relative excess")
    parser.add_argument("--layer", action="store_true", help="fit a layer of independent outputs")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--save-tables", type=Path, help="new file for independent verification")
    opts = parser.parse_args()
    if opts.layer and not opts.input:
        parser.error("--layer requires an input file")
    if not opts.layer and (opts.workers != 1 or opts.save_tables):
        parser.error("multiple workers and table export require --layer")
    with TemporaryDirectory() as work:
        solve = build(work)
        if opts.input is None:
            check(solve)
        else:
            with np.load(opts.input, allow_pickle=False) as data:
                if opts.layer:
                    result = fit_layer(solve, data["patches"], data["targets"], data["weights"],
                                       opts.workers, opts.reciprocal, opts.save_tables)
                else:
                    result = fit(solve, data["residual"], data["changes"], opts.reciprocal)
            print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
