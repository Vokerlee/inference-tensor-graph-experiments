"""Finite record codes for three Haar details from one continuous input box."""

from itertools import product


def attainable(rule):
    """Test the least attainable magnitudes in doubled grid units.

    A pair may touch the boundary only if both left endpoints belong
    to their rounding cells. The minimum over all three coordinates
    decides feasibility because the body is downward closed in magnitude.
    """
    if rule == "midpoint":
        labels = range(-15, 16, 2)
        limit = 16

        def lower(x):
            return abs(x) - 1, x == 1
    else:
        if rule not in {"inward", "even"}:
            raise ValueError(rule)
        labels = range(-7, 8)
        limit = 14

        def lower(x):
            return max(0, 2 * abs(x) - 1), x == 0 or (rule == "even" and x % 2 == 0)

    def compatible(first, second):
        a, closed_a = lower(first)
        b, closed_b = lower(second)
        return a + b < limit or (a + b == limit and closed_a and closed_b)

    return [
        (x, y, z) for x, y, z in product(labels, repeat=3)
        if compatible(x, y) and compatible(y, z) and compatible(z, x)
    ]


def pack(first, second):
    """Two 11-bit ranks below 1280 fit 21 bits by splitting off the tails."""
    if not (0 <= first < 1280 and 0 <= second < 1280):
        raise ValueError((first, second))
    if first >= 1024:
        return (2 << 19) | ((first - 1024) << 11) | second
    if second >= 1024:
        return (3 << 19) | ((second - 1024) << 11) | first
    return (first << 10) | second


def unpack(word):
    if not 0 <= word < 2**21:
        raise ValueError(word)
    if word < 2**20:
        return word >> 10, word & 1023
    tail = 1024 + ((word >> 11) & 255)
    other = word & 2047
    return (tail, other) if word >> 19 == 2 else (other, tail)


def audit_codes():
    counts = {}
    for rule in ("midpoint", "inward", "even"):
        cells = attainable(rule)
        rank = {label: i for i, label in enumerate(cells)}
        assert all(cells[rank[label]] == label for label in cells)
        counts[rule] = len(rank)
    assert counts == {"midpoint": 1232, "inward": 847, "even": 1035}
    for first, second in product(range(1280), repeat=2):
        assert unpack(pack(first, second)) == (first, second)
    return {"triples": counts, "ordered_pairs_checked": 1280**2}
