"""Finite converse check, independent of the projection program.

The only analytic inputs are the three remaining dimensions,
independent weight columns, fixed integer correction supports, and
the existence of the binary lower cube. No preferred intervals,
correction triples or projection matrices are assumed.
"""

from collections import Counter
from itertools import combinations, product
from struct import unpack

Vector = tuple[int, int, int]
ZERO = (0, 0, 0)
AXES = ((1, 0, 0), (0, 1, 0), (0, 0, 1))


def add(x: Vector, y: Vector) -> Vector:
    return x[0] + y[0], x[1] + y[1], x[2] + y[2]


def subtract(x: Vector, y: Vector) -> Vector:
    return x[0] - y[0], x[1] - y[1], x[2] - y[2]


def symmetric(points: set[Vector]) -> set[Vector]:
    return points | {subtract(ZERO, v) for v in points}


def bf16_profiles(width: int) -> dict[int, tuple[int, ...]]:
    """Python rounding on exact binary inputs and exact binary divisors."""
    cap = (1 << (width - 1)) - 1
    result = {}
    for word in range(65536):
        value = unpack(">f", (word << 16).to_bytes(4, "big"))[0]
        if abs(value) <= cap:
            result[word] = tuple(round(value / (1 << i)) for i in range(width))
    return result


def normalized_lower():
    """Enumerate all small normalized images of the lower seven bits."""
    cube = set(product((0, 1), repeat=3))
    candidates = {subtract(x, y) for x in symmetric(cube) for y in cube}

    def extend(points, extra):
        if len(extra) == 4:
            yield extra, symmetric(points)
            return
        for v in candidates:
            expanded = points | {add(x, v) for x in points}
            if len(symmetric(expanded)) < 21:
                yield from extend(expanded, extra + [v])

    for extras, image in extend(cube, []):
        for positions in combinations(range(7), 3):
            values = dict(zip(positions, AXES))
            rest = iter(extras)
            columns = tuple(values[i] if i in values else next(rest) for i in range(7))
            yield columns, image


def upper_offsets(columns, profiles):
    offsets = set()
    for profile in profiles:
        value = ZERO
        for bit, column in zip(profile, columns):
            if bit:
                value = add(value, column)
        offsets.add(value)
    return offsets


def masks_and_hit(bit_columns):
    """Return all passing supports and a small set meeting each of them."""
    # P = (PT) T^-1. Reducing the difference modulo two is a prefix xor.
    prefix = 0
    columns = []
    for vector in bit_columns:
        prefix ^= sum((x & 1) << i for i, x in enumerate(vector))
        columns.append(prefix)

    span = [frozenset({0})]
    for v in columns:
        span.extend(s | {x ^ v for x in s} for s in span.copy())
    accepted = [mask for mask, space in enumerate(span) if len(space) == 8]
    assert accepted
    for size in (1, 2):
        for labels in combinations(range(8), size):
            hit = sum(1 << t for t in labels)
            if all(hit & mask for mask in accepted):
                return len(accepted), size
    raise AssertionError(("no two-label certificate", bit_columns, accepted))


def audit_small_images(words):
    positive = set(f for w, f in words.items() if w < 32768)
    binary = {tuple(d - sum(f[i + 1:]) for i, d in enumerate(f)) for f in positive}
    assert all(set(y) <= {0, 1} for y in binary)
    assert len(positive) == len(binary)
    low = {y[:-1] for y in binary if not y[-1]}
    high = {y[:-1] for y in binary if y[-1]}
    assert low == set(product((0, 1), repeat=7))
    assert (0,) * 7 in high

    lower_seen = set()
    minimum_offsets = len(high)
    complete = set()
    for first, lower_image in normalized_lower():
        lower_seen.add(first)
        offsets = upper_offsets(first, high)
        minimum_offsets = min(minimum_offsets, len(offsets))
        # With no overlap even the positive upper block makes 21 images.
        assert len(lower_image) + len(offsets) >= 21
        for last in {subtract(x, y) for x in lower_image for y in offsets}:
            image = lower_image | symmetric({add(last, y) for y in offsets})
            if len(image) < 21:
                complete.add(first + (last,))
    assert complete and minimum_offsets >= 6

    hit_counts = Counter()
    accepted = 0
    for columns in complete:
        count, hit = masks_and_hit(columns)
        accepted += count
        hit_counts[hit] += 1
    return dict(
        words=len(words), profiles=len(set(words.values())),
        nonnegative_top_bit_set=len(high), normalized_lower=len(lower_seen),
        minimum_upper_offsets=minimum_offsets, small_normalized_maps=len(complete),
        masks_checked=256 * len(complete), masks_not_rejected=accepted,
        minimum_hit_size=dict(sorted(hit_counts.items())),
    )
