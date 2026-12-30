"""Search for price witnesses, independently checked against all column pairs."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from group_residual_check import CHANNELS, LEFT, RIGHT, ROWS, audit, distances
from tinyvit_return import DIGEST, codes, fingerprint, load_network


PARENT = Path("reports/statistics/2026-12-30-row-balance/row-balance.json")
PRICE_SCALE = 2**30


def fit_prices(features, norms, pairs):
    """Use a subset of pair constraints. This can only propose a witness."""
    groups = len(norms)
    n = len(pairs)
    edges = sparse.csr_matrix(
        (np.ones(2 * n), (np.repeat(np.arange(n), 2),
                          np.stack([LEFT[pairs], RIGHT[pairs]], axis=1).ravel())),
        shape=(n, CHANNELS),
    )
    # Maximize 31*(sum(v) - 54*h) - 15*sum(row prices * row norms).
    # Clipping every v at h yields the sum of the 202 smallest prices.
    constraints = sparse.bmat([
        [-sparse.csr_matrix(features[:, pairs].T), edges, None],
        [None, sparse.eye(CHANNELS), -np.ones((CHANNELS, 1))],
    ], format="csr")
    result = linprog(
        c=np.r_[15 * norms, np.full(CHANNELS, -31), 31 * 54],
        A_ub=constraints, b_ub=np.zeros(n + CHANNELS),
        A_eq=np.r_[np.ones(groups), np.zeros(CHANNELS + 1)][None, :],
        b_eq=[1.0], bounds=[(0, 14)] * (groups + CHANNELS + 1),
        method="highs",
    )
    if not result.success:
        raise RuntimeError(result.message)
    return result.x[:groups], result.x[groups:-1]


def safe_round(prices, values, distance):
    """Clip both ends of any violated pair, including constraints omitted by the LP."""
    row = np.maximum(0, np.rint(prices * PRICE_SCALE)).astype(np.int64)
    channel = np.maximum(0, np.floor(values * PRICE_SCALE)).astype(np.int64)
    available = row @ distance
    excess = channel[LEFT] + channel[RIGHT] - available
    # Reducing each endpoint by the full excess is safe even if one clips at zero.
    debit = np.zeros_like(channel)
    np.maximum.at(debit, LEFT, excess)
    np.maximum.at(debit, RIGHT, excess)
    return row, np.maximum(0, channel - debit)


def candidates(weights):
    distance = distances(weights)
    uniform = distance.sum(axis=0, dtype=np.int64)
    nearest = np.full(CHANNELS, 14 * ROWS, dtype=np.int64)
    np.minimum.at(nearest, LEFT, uniform)
    np.minimum.at(nearest, RIGHT, uniform)
    yield "nearest", np.full(ROWS, 2, dtype=np.int64), nearest

    # Start with one common price and then allow 64 independent prices.
    # Choose the closest pairs per column to avoid a dense LP on all pairs.
    pair_grid = np.full((CHANNELS, CHANNELS), np.inf)
    pair_grid[LEFT, RIGHT] = pair_grid[RIGHT, LEFT] = uniform
    mask = np.zeros_like(pair_grid, dtype=bool)
    near = np.argsort(pair_grid, axis=1, kind="stable")[:, :10]
    mask[np.arange(CHANNELS)[:, None], near] = True
    pairs = np.flatnonzero(mask[LEFT, RIGHT] | mask[RIGHT, LEFT])
    for width in (ROWS, 12):
        features = distance.reshape(-1, width, len(LEFT)).mean(axis=1)
        norms = np.abs(weights).sum(axis=1).reshape(-1, width).mean(axis=1)
        for iteration in range(6):
            row, values = fit_prices(features, norms, pairs)
            expanded = np.repeat(row / width, width)
            yield f"width-{width}-step-{iteration}", *safe_round(expanded, values, distance)
            violation = values[LEFT] + values[RIGHT] - row @ features
            if violation.max() <= 1e-8:
                break
            missing = np.flatnonzero(violation > 1e-8)
            worst = missing[np.argsort(-violation[missing], kind="stable")[:512]]
            pairs = np.union1d(pairs, worst)


def certificate(weights):
    best = None
    for method, row, channel in candidates(weights):
        current = {"method": method, "row_prices": row.tolist(), "channel_prices": channel.tolist()}
        current["result"] = audit(weights, current)
        if best is None or current["result"]["required_singletons"] > best["result"]["required_singletons"]:
            best = current
        if best["result"]["excluded"]:
            break
    return best


def main():
    frozen = json.loads(PARENT.read_text())
    assert frozen["checkpoint_sha256"] == DIGEST
    with TemporaryDirectory() as temp:
        blocks = load_network(Path(temp)).stages[2].blocks
    assert len(blocks) == len(frozen["blocks"]) == 6
    report = {"checkpoint_sha256": DIGEST, "blocks": []}
    for index, (block, parent) in enumerate(zip(blocks, frozen["blocks"], strict=True)):
        weights, _ = codes(block.attn.qkv.weight.detach(), 7)
        digest = fingerprint(weights)
        assert parent["weight_digest"] == digest
        witness = certificate(weights)
        print("groups", index, witness["method"], witness["result"], flush=True)
        report["blocks"].append({"weight_digest": digest, **witness})
    Path("group-residual.json").write_text(json.dumps(report, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
