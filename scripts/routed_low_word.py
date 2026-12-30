"""Bounds on the low word of a routed V4 packet, before looking at values."""

import numpy as np


def half_gap(weights, spacing):
    """Residual to the first even half-tie, in units of 1/(2W)."""
    total = sum(weights)
    target = total // (2 * spacing)
    limit = (1 << (target + 1)) - 1
    reachable = 1
    for weight in weights:
        if 0 < weight <= target:
            reachable |= (reachable << weight) & limit
            if reachable.bit_length() == target + 1:
                break
    return total - 2 * spacing * (reachable.bit_length() - 1)


def tail_plan(mass):
    """Use only the original route order. Reject a drop if any row exceeds its cap."""
    remaining = 2 * mass.sum(axis=-1)
    drop = np.zeros((mass.shape[0], 16), bool)
    for j in reversed(range(16)):
        cost = 3 * mass[:, :, j]
        accept = (cost <= remaining).all(axis=1)
        remaining[accept] -= cost[accept]
        drop[:, j] = accept
    return drop


def masks():
    ids = sorted(range(1 << 16), key=int.bit_count, reverse=True)
    return ((np.asarray(ids)[:, None] >> np.arange(16)) & 1).astype(np.float32)


class Envelope:
    """Compare every two-word mask and intersect fixed rank masks across the trace."""

    def __init__(self):
        self.candidates = masks()
        self.cardinality = self.candidates.sum(axis=1).astype(int)
        self.fixed = np.ones((18, 2, len(self.candidates)), bool)

    def evaluate(self, block, weights, mass, drop):
        n = len(weights)
        assert weights.shape == (n, 32, 64)
        total = weights.sum(axis=-1)
        assert total.min() > 0 and total.max() < 65536
        gap = np.array([half_gap(r, 4) for r in weights.reshape(-1, 64).tolist()]).reshape(n, 32)
        possible = (6 * mass <= gap[:, :, None]).all(axis=1)
        empty = (mass == 0).all(axis=1)
        assert np.all(~empty | possible)
        best = np.zeros((n, 2), int)
        # All quantities passed to SGEMM are non-negative integers. Every
        # product and partial sum is below 2**24, including the final sum.
        for j in range(n):
            scaled = (6 * mass[j].T).astype(np.float32)
            test = self.candidates @ scaled
            for which, cap in enumerate((4 * total[j], 4 * total[j] + gap[j])):
                feasible = (test <= cap.astype(np.float32)).all(axis=1)
                assert feasible[-1]
                best[j, which] = self.cardinality[feasible.argmax()]
                self.fixed[block, which] &= feasible

        count = drop.sum(axis=1)
        assert np.all(count <= best[:, 0]) and np.all(best[:, 0] <= best[:, 1])
        return {
            "zero_packets": int(empty.sum()),
            "exact_unresolved_including_zero": int(possible.sum()),
            "median_gap": float(np.median(gap)),
            "max_gap": int(gap.max()),
            "safe_optimal_drops": int(best[:, 0].sum()),
            "possible_optimal_drops": int(best[:, 1].sum()),
            "closed_routes": int((best[:, 0] == best[:, 1]).sum()),
            "tail_meets_upper": int((count == best[:, 1]).sum()),
        }

    def fixed_ranks(self):
        return self.cardinality[self.fixed.argmax(axis=-1)].tolist()


def controls():
    weights = np.full((2, 32, 64), 512)
    weights[1] = 0
    weights[1, :, 0] = 32768
    mass = weights.reshape(2, 32, 16, 4).sum(axis=-1)
    drop = tail_plan(mass)
    assert drop.sum(axis=-1).tolist() == [10, 15]
    envelope = Envelope()
    result = envelope.evaluate(0, weights, mass, drop)
    assert result["closed_routes"] == 2
    assert result["possible_optimal_drops"] == 25
    assert result["exact_unresolved_including_zero"] == result["zero_packets"] == 15
    assert envelope.fixed_ranks()[0] == [10, 10]
    # Exhaust both endpoints over every retained prefix on two sites,
    # including half ties.
    values = np.arange(-8, 8)
    for left in range(13):
        for right in range(13):
            if not (total := left + right):
                continue
            for hidden in ((1, 0), (0, 1), (1, 1)):
                a, b = [values[::4 if flag else 1] for flag in hidden]
                lo = a[:, None] * left + b[None, :] * right
                lost = left * hidden[0] + right * hidden[1]
                span = (np.rint((lo + 3 * lost) / total) - np.rint(lo / total)).max()
                for tolerance in (0, 1):
                    safe = 6 * lost <= 4 * tolerance * total
                    possible = 6 * lost <= 4 * tolerance * total + half_gap([left, right], 4)
                    assert not safe or span <= 2 * tolerance
                    assert span > 2 * tolerance or possible
    # For 67:33 the mass exceeds 2/3, yet the endpoint diameters
    # are all two. Small-denominator weights need not exhibit this.
    lo = values[::4, None] * 67 + values[None, :] * 33
    assert (np.rint((lo + 201) / 100) - np.rint(lo / 100)).max() == 2
    assert 400 < 402 <= 400 + half_gap([67, 33], 4)
