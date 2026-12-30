"""Exact verification of row-wise bounds and activation record lengths."""

import numpy as np


POSITIONS = 196
CHANNELS = 256
ROWS = 768
UNIT = 256 * 8
REFERENCE = 4 * POSITIONS * CHANNELS
SCALE = 1 << 32
LOG_SCALE = 1 << 14


def menu(binary):
    return [1 << i for i in range(9)] if binary else list(range(1, 257))


def label_count(width):
    return (255 + int(width)) // int(width)


def gain_upper(width):
    """Round log2(16 / label_count) up by an exact integer power."""
    floor = (label_count(width)**LOG_SCALE).bit_length() - 1
    return (4 * LOG_SCALE - floor) * (SCALE // LOG_SCALE)


def record_cost(width):
    return (label_count(width)**POSITIONS - 1).bit_length()


def grouped_rows(weights, group):
    assert group in (1, 32)
    assert weights.shape == (ROWS, CHANNELS)
    assert np.abs(weights).max() <= 7
    return np.abs(weights.astype(np.int64)).reshape(ROWS, -1, group).sum(axis=2)


def verify(weights, certificate):
    group = certificate["group"]
    allowed = menu(certificate["binary"])
    coefficients = grouped_rows(weights, group)
    multipliers = certificate["row_multipliers"]
    assert len(multipliers) == ROWS
    assert all(type(y) is int and y >= 0 for y in multipliers)
    assert sum(multipliers) <= 4096 * SCALE
    # For any row group, even after multiplication by 240 the sum
    # is below 4096 * 2^32 * 7 * 32 * 240 < 2^63.
    cost = coefficients.T @ np.array(multipliers, dtype=np.int64)
    penalties = []
    for width in allowed:
        penalties.append(group * gain_upper(width) - (width - 16) * cost)
    upper = sum(int(value) for value in np.max(penalties, axis=0))
    assert upper >= 0
    bit_limit = min(REFERENCE, (upper * POSITIONS) // SCALE)
    if certificate["binary"]:
        # Tied binary settings recur unchanged at every position.
        bit_limit = (bit_limit // (POSITIONS * group)) * POSITIONS * group

    assignment = certificate["widths"]
    assert len(assignment) == CHANNELS // group
    assert all(type(width) is int and width in allowed for width in assignment)
    slack = coefficients @ (16 - np.asarray(assignment, dtype=np.int64))
    assert slack.min() >= 0
    bits = group * sum(record_cost(width) for width in assignment)
    saved = REFERENCE - bits
    assert 0 <= saved <= bit_limit
    return {
        "saved_bits": saved,
        "max_saved_bits": bit_limit,
        "units_saved": saved // UNIT,
        "max_units_saved": bit_limit // UNIT,
        "min_double_slack": int(slack.min()),
        "tight_rows": int((slack == 0).sum()),
        "uniform_optimal": bit_limit == 0,
    }
