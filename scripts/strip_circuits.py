"""Integer circuits for two independent strips sharing a three-by-three filter."""

from itertools import product

CHANNELS = 128
PEAK = 6
WEIGHT_PEAK = 7
MAX_OUTPUT = CHANNELS * 9 * PEAK * WEIGHT_PEAK
POINTS = (0, None, 1, -1, 2, -2)
MASK = (1 << 17) - 1


def transform(row):
    """Twelve ordered vector additions. Shifts select a wired operand."""
    x0, x1, x2, x3, x4, x5 = row
    a = x4 - (x2 << 2)
    b = x3 - (x1 << 2)
    c = x4 - x2
    d = x3 - x1
    e = x0 - x2
    f = x5 - x3
    return c + (e << 2), f - (d << 2), a + b, a - b, c + (d << 1), c - (d << 1)


def panels(first, second, weights):
    """Coefficients of the two physical arms, ordered by issue."""
    u1, u2, u3 = first
    v1, v2, v3 = second
    w1, w2, w3 = weights
    return (
        ((u1 - v1, w1), (u2, w2)),
        ((v2, w2), (v3 - u3, w3)),
        ((v1, w1), (u3, w3)),
    )


def negated_numerators(pairs):
    """Six reductions, four pair sums/differences, eight inverse operations."""
    y0, inf, p, m, q, n = (a + shared for a, shared in pairs)
    s1, d1 = p + m, p - m
    s2, d2 = q + n, q - n
    three0 = y0 + (y0 << 1)
    three_inf = inf + (inf << 1)
    even = (s1 << 2) - s2
    odd = d1 - (d2 << 1)
    return (
        even - (three0 << 1),
        ((d1 << 1) - d2) << 1,
        (s1 - s2) << 2,
        (odd - (three_inf << 1)) << 2,
    )


def decode(negative):
    """Exact division by 24 on valid numerators in the known signed range."""
    assert negative % 24 == 0
    word = (negative >> 3) & MASK
    for shift in (2, 4, 8, 16):
        word = (word + (word << shift)) & MASK
    signed = word - (1 << 17) if word >> 16 else word
    assert abs(signed) <= MAX_OUTPUT and -24 * signed == negative
    return signed


def check_product(inputs, kernel, copies):
    # Replicating one channel tests the full accumulator range at copies=128.
    u, v = (list(zip(*map(transform, inputs[start:start + 3]))) for start in (0, 3))
    streams = []
    for p, left, right in zip(POINTS, u, v):
        weights = [c if p is None else a + p * (b + p * c) for a, b, c in kernel]
        issued = []
        for row in panels(left, right, weights):
            assert all(abs(x) <= 120 and abs(w) <= 49 for x, w in row)
            value = copies * sum(x * w for x, w in row)
            assert -(1 << 23) <= value < 1 << 23
            issued.append(value)
        streams.append(issued)
    for side in range(2):
        pairs = ((row[side], row[2]) for row in streams)
        actual = list(map(decode, negated_numerators(pairs)))
        for out, value in enumerate(actual):
            reference = sum(inputs[3 * side + y][out + x] * kernel[y][x]
                            for y in range(3) for x in range(3))
            assert value == copies * reference


def basis(width, index):
    return [int(i == index) for i in range(width)]


def rows(line, n):
    return [line[i:i + n] for i in range(0, len(line), n)]


def check_arithmetic():
    for src, tap in product(range(36), range(9)):
        check_product(rows(basis(36, src), 6), rows(basis(9, tap), 3), 1)
    for a, b, w in product((-PEAK, PEAK), (-PEAK, PEAK), (-WEIGHT_PEAK, WEIGHT_PEAK)):
        check_product([[a] * 6] * 3 + [[b] * 6] * 3, [[w] * 3] * 3, CHANNELS)
    for x in range(-MAX_OUTPUT, MAX_OUTPUT + 1):
        assert decode(-24 * x) == x
    # Bound any prefix of a matrix sum, including either partial arm.
    word = 2 * CHANNELS * 120 * 49
    assert word < 1 << 23
    # Each recovered point is bounded by 2*word. The largest inverse
    # coefficient L1 norm is 48 (24 + 8 + 16), including input shifts.
    assert 48 * 2 * word < 1 << 31
    return dict(basis_products=36 * 9, endpoint_products=8, partial_bound=word,
                numerator_bound=48 * 2 * word, signed_output_bound=MAX_OUTPUT,
                divisions=2 * MAX_OUTPUT + 1)
