"""Bounds for a K256 projection with independently encoded 16-bit partials."""

from dataclasses import dataclass

import numpy as np


LIMIT = 32767
PEAK = 127
HALF = 128
MASS_LIMIT = LIMIT // PEAK


def bank_cost(weights):
    """Minimum signed magnitude after dividing out the common factor."""
    common = np.gcd.reduce(weights, axis=-1)
    return weights.sum(axis=-1) // np.maximum(common, 1)


def impossible_column(row):
    """Exclude every balanced placement, even one chosen for just this output."""
    if row.sum() <= 2 * MASS_LIMIT or not np.any(row == 1):
        return False
    for divisor in (2, 3, 5, 7):
        movable = row % divisor == 0
        if movable.sum() < HALF:
            continue
        heaviest = np.sort(row[movable])[-HALF:].sum()
        if row.sum() - heaviest <= MASS_LIMIT:
            return False
    return True


def mass_thresholds(weights):
    """Compile the largest safe absolute sum, one threshold per output and bank."""
    descending = np.sort(weights, axis=-1)[..., ::-1]
    total = np.cumsum(descending, axis=-1) * PEAK
    safe = (total <= LIMIT).sum(axis=-1)
    before = np.maximum(0, safe - 1)[..., None]
    used = np.take_along_axis(total, before, axis=-1)[..., 0]
    used = np.where(safe == 0, 0, used)
    after = np.minimum(safe, HALF - 1)[..., None]
    next_weight = np.take_along_axis(descending, after, axis=-1)[..., 0]
    extra = (LIMIT - used) // np.maximum(next_weight, 1)
    return np.minimum(HALF * PEAK, safe * PEAK + extra)


def serpentine(absolute):
    """One common channel permutation, assigning successive pairs in opposite order."""
    order = np.argsort(-absolute.sum(axis=0), kind="stable").reshape(-1, 4)
    return np.concatenate([order[:, [0, 3]].ravel(), order[:, [1, 2]].ravel()])


def normalized_layout(absolute):
    cost = bank_cost(absolute.reshape(-1, 2, HALF))
    safe = np.all(cost <= MASS_LIMIT, axis=1)
    return {
        "columns_needing_fallback": int((~safe).sum()),
        "native_panels_needing_fallback": int((~safe.reshape(-1, HALF).all(axis=1)).sum()),
        "largest_normalized_mass": int(cost.max()),
    }


def static_summary(absolute):
    excluded = np.array([impossible_column(row) for row in absolute])
    readers = excluded.reshape(8, 3, 32).sum(axis=(0, 2))
    native = normalized_layout(absolute)
    balanced = normalized_layout(absolute[:, serpentine(absolute)])
    assert excluded.sum() <= min(d["columns_needing_fallback"] for d in (native, balanced))
    return {
        "excluded_under_any_partition": int(excluded.sum()),
        "excluded_by_qkv": readers.tolist(),
        "native": native,
        "serpentine": balanced,
    }


def partials(features, weights):
    return [x @ w.T for x, w in zip(np.hsplit(features, 2), np.hsplit(weights, 2))]


def panel_safe(left, right):
    inside = (left >= -32768) & (left <= LIMIT) & (right >= -32768) & (right <= LIMIT)
    return inside.reshape(len(left), -1, HALF).all(axis=-1)


def narrow(x):
    """Round-trip through a signed field, checking the range before the cast."""
    if x.min() < -32768 or x.max() > LIMIT:
        raise ArithmeticError("field bound violated")
    return x.astype(np.int16).astype(np.int32)


@dataclass
class ReturnPlan:
    weights: np.ndarray
    mass: np.ndarray
    squared: np.ndarray
    static: dict

    @classmethod
    def compile(cls, weights):
        assert weights.shape == (768, 256) and weights.dtype == np.int32
        assert np.abs(weights).max() <= 7
        absolute = np.abs(weights)
        banks = absolute.reshape(6, HALF, 2, HALF)
        mass = mass_thresholds(banks).min(axis=1)
        squared = (banks**2).sum(axis=-1).max(axis=1)
        return cls(weights, mass, squared, static_summary(absolute))

    def apply(self, features):
        assert features.dtype == np.int32 and np.abs(features).max() <= PEAK
        x = features.reshape(-1, 2, HALF)
        norms = np.abs(x).sum(axis=2)
        accepted = (norms[:, None, :] <= self.mass).all(axis=-1)
        squared = (x**2).sum(axis=2)
        energy_safe = (squared[:, None, :] * self.squared <= LIMIT**2).all(axis=-1)

        # The baseline and the oracle are diagnostics. Only accepted drives dispatch.
        full = features @ self.weights.T
        oracle = panel_safe(*partials(features, self.weights))
        assert not np.any((accepted | energy_safe) & ~oracle)
        result = np.empty_like(full)
        for panel, weight in enumerate(np.vsplit(self.weights, len(self.mass))):
            dest = result[:, panel * HALF : (panel + 1) * HALF]
            fast = accepted[:, panel]
            if fast.any():
                parts = partials(features[fast], weight)
                dest[fast] = narrow(parts[0]) + narrow(parts[1])
            if not fast.all():
                high, low = np.divmod(features[~fast], 16)
                low_left, low_right = partials(low, weight)
                high_left, high_right = partials(high, weight)
                dest[~fast] = narrow(low_left) + narrow(low_right) + 16 * (
                    narrow(high_left) + narrow(high_right)
                )
        np.testing.assert_array_equal(result, full)
        return result, accepted, energy_safe, oracle


def arithmetic_controls():
    weights = np.array([[0] * HALF, [2] * HALF, [7] * HALF], dtype=np.int32)
    assert mass_thresholds(weights).tolist() == [16256, 16256, 4681]
    assert impossible_column(np.array([1] + [5] * 127 + [7] * 128))
    assert not impossible_column(np.array([1] * 128 + [6] * 128))
    rows = np.array([[1] * 256, [127] * 256, [-127] * 256], dtype=np.int32)
    plan = ReturnPlan.compile(np.full((768, 256), 7, dtype=np.int32))
    result, fast, _, oracle = plan.apply(rows)
    assert fast[:, 0].tolist() == [True, False, False]
    assert np.array_equal(fast, oracle) and result[-1, -1] == -127 * 7 * 256
