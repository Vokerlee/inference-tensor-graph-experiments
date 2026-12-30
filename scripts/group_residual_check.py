"""Integer audit for fixed-partition exclusions in a 256-input matrix."""

import numpy as np


CHANNELS = 256
ROWS = 768
LEFT, RIGHT = np.triu_indices(CHANNELS, 1)


def distances(weights):
    assert weights.shape == (ROWS, CHANNELS)
    assert np.issubdtype(weights.dtype, np.integer)
    assert weights.min() >= -7 and weights.max() <= 7
    narrow = weights.astype(np.int8)
    return np.abs(narrow[:, LEFT] - narrow[:, RIGHT])


def audit(weights, certificate):
    rows = certificate["row_prices"]
    channels = certificate["channel_prices"]
    assert len(rows) == ROWS and len(channels) == CHANNELS
    assert all(type(p) is int and p >= 0 for p in rows + channels)
    assert 0 < sum(rows) <= 2**36
    assert max(channels) <= 14 * sum(rows)
    # Distances, totals and products below are bounded by 31*256*14*2^36.
    price = np.asarray(rows, dtype=np.int64)
    values = np.asarray(channels, dtype=np.int64)
    distance = price @ distances(weights)
    gap = distance - values[LEFT] - values[RIGHT]
    assert gap.min() >= 0

    budget = 15 * int(price @ np.abs(weights).sum(axis=1))
    ordered = sorted(channels)
    required = next(count for count in range(CHANNELS + 1)
                    if 31 * sum(ordered[:CHANNELS - count]) <= budget)
    groups = min(required + 1, CHANNELS)
    # ceil(log2(32^(groups-2) / 7875)) with floor(log2(7875)) = 12.
    return {
        "checked_pairs": len(LEFT),
        "smallest_pair_slack": int(gap.min()),
        "target": budget,
        "cost_at_54": 31 * sum(ordered[:202]),
        "required_singletons": required,
        "required_groups": groups,
        "side_bits_at_least": max(0, 5 * (groups - 2) - 12),
        "excluded": required >= 55,
    }
