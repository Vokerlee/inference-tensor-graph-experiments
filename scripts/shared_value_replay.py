"""Evaluate the shared-column route on the fixed development capture."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from normalized_rows import projected_grid, round_total, two_choices
from verify_row_bounds import audit


ROOT = Path("reports/statistics/2026-12-04-attention-mass-transfer/"
            "results/attention-mass-transfer-v2-20261204")
H = 127
N = 128


def proportional_integers(values):
    ratios = [float(v).as_integer_ratio() for v in values]
    unit = max(den for _, den in ratios)
    return [num * (unit // den) for num, den in ratios]


def endpoints(scaled):
    base = np.floor(scaled).astype(np.int64)
    r = 2 * (scaled - base)
    high = r >= 1
    t = r - high

    def upper(y):
        mean = t.mean() + y.mean()
        if mean <= 1:
            return (1 - t[~y]).sum() * mean
        return t[y].sum() * (2 - mean)

    return base + (high & (upper(~high) < upper(high)))


def plans(data):
    weights = proportional_integers(data)
    local = data / data.sum()
    peak = H / local.max()
    guarded = min(peak, 194.0)
    nearest = np.floor(peak * local + 0.5).astype(np.int64)
    static = round_total(weights, H, 159, fixed=159)
    variable = round_total(weights, H, 186)
    yield "static159", static, 159, False
    yield "variable186", variable, sum(variable), False
    yield "fixed_sorted", projected_grid(weights, H), H, True
    yield "fixed_two", two_choices(weights, H)[0], H, True
    yield "guarded_two", endpoints(guarded * local), guarded, True
    yield "peak_raw", nearest, peak, False
    yield "peak_normalized", nearest, int(nearest.sum()), False
    yield "peak_mean", nearest, peak, True
    yield "peak_two", endpoints(peak * local), peak, True


def study(resolution):
    source = ROOT / f"resolution-{resolution}.npz"
    reference_sq = original_sq = value_sq = 0.0
    full_mass = 0.0
    rows = tiles = 0
    stats = defaultdict(Counter)
    with np.load(source, allow_pickle=False) as archive:
        for name in sorted(k[:-2] for k in archive if k.endswith("-p")):
            p = archive[name + "-p"].astype(np.float64)
            v = archive[name + "-v"].astype(np.float64)
            p /= p.sum(axis=1, keepdims=True)
            rows += len(p)
            original = p @ v
            original_sq += float(np.square(original).sum())
            reference = original.copy()
            deltas = defaultdict(lambda: np.zeros_like(reference))
            for start in range(0, len(v) - N + 1, N):
                block = slice(start, start + N)
                panel = v[block]
                scale = np.max(np.abs(panel), axis=0) / H
                scale[scale == 0] = 1
                integer = np.rint(panel / scale).astype(np.int64)
                shared = integer.sum(axis=0)
                assert np.abs(integer).max() <= H
                decoded = integer * scale
                reference += p[:, block] @ (decoded - panel)
                for j, data in enumerate(p[:, block]):
                    mass = data.sum()
                    if mass == 0:
                        continue
                    full_mass += float(mass)
                    tiles += 1
                    target = (data / mass) @ decoded
                    for method, codes, unit, center in plans(data):
                        c = np.asarray(codes, dtype=np.int64)
                        assert c.min() >= 0 and c.max() <= H
                        total = int(c.sum())
                        products = np.cumsum(c[:, None] * integer, axis=0)
                        peak_sum = int(np.abs(products).max())
                        vector = products[-1].astype(np.float64)
                        if center:
                            vector += ((unit - total) / N) * shared
                        prediction = vector / unit * scale
                        diff = prediction - target
                        deltas[method][j] += mass * diff
                        record = stats[method]
                        record["over_safe_sum"] += int(total > 258)
                        record["over_signed16"] += int(products.min() < -32768 or products.max() > 32767)
                        record["peak_sum"] = max(total, record["peak_sum"])
                        record["peak_partial"] = max(peak_sum, record["peak_partial"])
                        record["weighted_tile_sq"] += float(mass * mass * (diff @ diff))
            reference_sq += float(np.square(reference).sum())
            value_sq += float(np.square(reference - original).sum())
            for key, delta in deltas.items():
                stats[key]["sq"] += float(np.square(delta).sum())
                stats[key]["both_sq"] += float(np.square(delta + reference - original).sum())

    for key, record in stats.items():
        record["relative"] = (record.pop("sq") / reference_sq)**0.5
        record["combined"] = (record.pop("both_sq") / original_sq)**0.5
        if key.startswith(("static", "variable", "fixed", "guarded")):
            assert not record["over_safe_sum"] and not record["over_signed16"]
    return dict(sha256=sha256(source.read_bytes()).hexdigest(), rows=rows,
                tiles=tiles, mean_full_mass=full_mass / rows, value_only=(value_sq / original_sq)**0.5,
                methods=stats)


def main():
    result = dict(checks=audit(), development={str(k): study(k) for k in [256, 512]})
    Path("shared-value-sum.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
