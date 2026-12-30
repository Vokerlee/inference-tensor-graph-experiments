"""Find row prices and checked interval assignments for the frozen projection suite."""

from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from row_balance_check import SCALE, grouped_rows, gain_upper, menu, record_cost, verify
from tinyvit_return import DIGEST, codes, fingerprint, load_network


PARENT = Path("reports/statistics/2026-12-30-tinyvit-return/tinyvit-return.json")


def hull(binary):
    """Keep vertices of the upper concave envelope of rounded gains."""
    points = []
    for width in menu(binary):
        gain = gain_upper(width)
        while len(points) >= 2:
            (a, x), (b, y) = points[-2:]
            if (y - x) * (width - b) > (gain - y) * (b - a):
                break
            points.pop()
        points.append((width, gain))
    return np.asarray(points, dtype=np.int64).T


def prices_and_fractions(matrix, group, binary):
    rows, channels = matrix.shape
    widths, gains = hull(binary)
    count = len(widths)
    # Minimize sum(t) subject to v = |W|^T y and
    # t[i] + (d - 16) v[i] >= group * gain(d) for every size d.
    identity = sparse.eye(channels, format="csr")
    equality = sparse.hstack([sparse.csr_matrix(matrix.T), -identity, sparse.csr_matrix(identity.shape)])
    inequalities = sparse.hstack([
        sparse.csr_matrix((channels * count, rows)),
        sparse.kron(identity, (16 - widths)[:, None]),
        sparse.kron(identity, -np.ones((count, 1))),
    ])
    opt = linprog(
        c=np.r_[np.zeros(rows + channels), np.ones(channels)],
        A_ub=inequalities, b_ub=np.tile(-group * gains / SCALE, channels),
        A_eq=equality, b_eq=np.zeros(channels),
        bounds=[(0, None)] * (rows + channels) + [(None, None)] * channels,
        method="highs",
    )
    if not opt.success:
        raise RuntimeError(opt.message)
    prices = np.maximum(0, np.rint(opt.x[:rows] * SCALE)).astype(np.int64)
    fractions = -opt.ineqlin.marginals.reshape(channels, count)
    assert np.allclose(fractions.sum(axis=1), 1.0, atol=1e-6)
    return prices, widths, np.maximum(0, fractions)


def assignments(matrix, widths, fractions):
    """Round the relaxed proposals. All candidates face the original integer rows."""
    channels = matrix.shape[1]
    yield np.full(channels, 16, dtype=np.int64)
    rng = np.random.default_rng(20261230)
    cdf = fractions.cumsum(axis=1)
    cdf[:, -1] = 1.0
    draws = rng.random((channels, 1024))
    draws[:, :3] = [1e-7, 0.5, 1 - 1e-7]
    indices = np.stack([
        np.searchsorted(probability, values)
        for probability, values in zip(cdf, draws, strict=True)
    ])
    chosen = widths[indices]
    # The matrix multiplication below filters proposals only.
    over = matrix.astype(float) @ (chosen.astype(float) - 16)
    cost = np.array([record_cost(d) for d in widths])[indices].sum(axis=0)
    excess = over.max(axis=0)
    feasible = np.flatnonzero(excess <= 0)
    if len(feasible):
        yield chosen[:, feasible[np.argmin(cost[feasible])]]

    # Repair the closest failing proposals by tightening intervals.
    # This greedy pass never supplies a lower bound on packet cost.
    bad = np.flatnonzero(excess > 0)
    for proposal in bad[np.argsort(excess[bad], kind="stable")[:12]]:
        index = indices[:, proposal].copy()
        violation = matrix @ (widths[index] - 16)
        for _ in range(channels):
            if violation.max() <= 0:
                yield widths[index]
                break
            before = widths[index]
            delta = before - widths[np.maximum(index - 1, 0)]
            priority = matrix[violation.argmax()] * delta
            col = int(priority.argmax())
            if priority[col] <= 0:
                break
            violation -= matrix[:, col] * delta[col]
            index[col] -= 1


def analyze(weights, group, binary):
    matrix = grouped_rows(weights, group)
    prices, widths, fractions = prices_and_fractions(matrix, group, binary)
    proposal = min(assignments(matrix, widths, fractions),
                   key=lambda ds: sum(record_cost(d) for d in ds))
    certificate = {
        "group": group,
        "binary": binary,
        "row_multipliers": prices.tolist(),
        "widths": proposal.tolist(),
    }
    certificate["result"] = verify(weights, certificate)
    return certificate


def show(index, case):
    result = case["result"]
    label = "binary" if case["binary"] else "packed"
    hist = sorted(Counter(case["widths"]).items())
    print("balance", index, case["group"], label,
          result["saved_bits"], result["max_saved_bits"],
          result["units_saved"], result["max_units_saved"], hist, flush=True)


def main():
    parent = json.loads(PARENT.read_text())
    with TemporaryDirectory() as temp:
        model = load_network(Path(temp))
    blocks = model.stages[2].blocks
    assert len(parent["blocks"]) == len(blocks) == 6
    report = {"checkpoint_sha256": DIGEST, "blocks": []}
    for index, (block, frozen) in enumerate(zip(blocks, parent["blocks"], strict=True)):
        weights, _ = codes(block.attn.qkv.weight.detach(), 7)
        digest = fingerprint(weights)
        assert digest == frozen["weight_digest"]
        cases = []
        for group in (32, 1):
            for binary in (True, False):
                case = analyze(weights, group, binary)
                show(index, case)
                cases.append(case)
        report["blocks"].append({"weight_digest": digest, "cases": cases})
    Path("row-balance.json").write_text(json.dumps(report, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
