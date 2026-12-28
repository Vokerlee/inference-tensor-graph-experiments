"""Fit one nine-site squared residual with an exact or relative certificate.

Input .npz fields are residual[P] and changes[9,8,P]. At a site, 0
leaves the residual unchanged and choice k adds changes[site,k-1].
Units are prediction values, without division by the sample count.
This adapter is a small example for trusted, finite arrays.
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


def fit(solve, residual, changes, reciprocal):
    if not isinstance(reciprocal, int) or not 0 <= reciprocal <= 1000000:
        raise ValueError("reciprocal must be an integer from 0 to 1000000")
    if np.iscomplexobj(residual) or np.iscomplexobj(changes):
        raise ValueError("the objective requires real-valued arrays")
    residual = np.ascontiguousarray(residual, dtype=np.float64)
    changes = np.ascontiguousarray(changes, dtype=np.float64)
    costs, payload, offset = encode(residual, changes)
    order = np.empty(9, np.int64)
    out = np.empty(33, np.int64)
    args = costs, payload, offset, order, out
    if solve(*(a.ctypes.data for a in args), 1, 1, reciprocal):
        raise ValueError("unsupported scale or factor, no certificate returned")
    choices = out[21:30].tolist()
    d, lo, hi = int(offset[0]), int(out[31]), int(out[20])
    # Reprice directly from the integer tables without the search guide.
    c, pairs = costs[:81].reshape(9, 9), costs[81:].reshape(36, 9, 9)
    i, j = np.triu_indices(9, 1)
    x = np.asarray(choices)
    score = c[np.arange(9), x].sum() + pairs[np.arange(36), x[i], x[j]].sum()
    if score != hi or lo > hi:
        raise ArithmeticError("the returned integer assignment failed direct pricing")
    if lo != hi and (not reciprocal or reciprocal*(hi-lo) > max(0, d+lo)):
        raise ArithmeticError("the returned interval does not meet the requested tolerance")
    final = residual.copy()
    for site, k in enumerate(choices):
        if k:
            final += changes[site, k-1]
    return dict(order=order.tolist(), labels=choices, expansions=int(out[30]),
                reference_units=d, lower_units=d+lo, selected_units=d+hi,
                unit=1/UNIT, direct_mse=float(final @ final / len(final)))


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
    opts = parser.parse_args()
    with TemporaryDirectory() as work:
        solve = build(work)
        if opts.input is None:
            check(solve)
        else:
            with np.load(opts.input, allow_pickle=False) as data:
                result = fit(solve, data["residual"], data["changes"], opts.reciprocal)
            print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
