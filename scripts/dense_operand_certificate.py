"""Exact certificates for byte-wide minimal 3 by 3 filtering."""

from fractions import Fraction
from itertools import product
from math import gcd, isqrt, lcm

import numpy as np


SHAPES = ((3, 11), (4, 7), (5, 5), (7, 4), (11, 3))


def determinant(rows):
    """Fraction-free elimination, with checked exact divisions."""
    a = [list(map(int, row)) for row in rows]
    sign = previous = 1
    for i in range(len(a) - 1):
        if not a[i][i]:
            pivot = next((j for j in range(i + 1, len(a)) if a[j][i]), None)
            if pivot is None:
                return 0
            a[i], a[pivot] = a[pivot], a[i]
            sign *= -1
        for row in a[i + 1:]:
            for j in range(i + 1, len(a)):
                row[j], remainder = divmod(a[i][i] * row[j] - row[i] * a[i][j], previous)
                assert remainder == 0
        previous = a[i][i]
    return sign * a[-1][-1]


def minors(g):
    """A gcd of one in any subset of full minors suffices."""
    result = []
    common = 0
    for start in range(len(g) - 8):
        det = determinant(g[start:start + 9])
        if gcd(common, det) != common:
            result.append((start, det))
            common = gcd(common, det)
        if common == 1:
            break
    return common, result


def height_limit(g):
    """Bound integer coefficients v from |Gv| <= 127 using an exact left inverse."""
    gram = (g.T @ g).tolist()
    den = determinant(gram)
    assert den > 0
    adj = np.empty((9, 9), dtype=object)
    for i, j in product(range(9), repeat=2):
        cut = [r[:i] + r[i + 1:] for r in gram[:j] + gram[j + 1:]]
        adj[i, j] = (-1)**(i + j) * determinant(cut)
    left = adj @ g.T.astype(object)
    assert np.array_equal(left @ g.astype(object), den * np.eye(9, dtype=object))
    norm = max(sum(map(abs, row)) for row in left)
    height = isqrt(127 * norm // den)
    return height, str(Fraction(norm, den))


def power(node, degree):
    b, a = node
    return [b**(degree - i) * a**i for i in range(degree + 1)]


def evaluate(pair, h, w):
    axis, other = pair
    return [x * y for x in power(axis, h + 1) for y in power(other, w + 1)]


def candidates(limit):
    """Projective rational pairs, including infinity and both signs."""
    points = [(0, 1)] + [(b, a) for b in range(1, limit + 1)
                         for a in range(-limit, limit + 1) if gcd(b, a) == 1]
    return [(x, y) for x, y in product(points, repeat=2)
            if max(map(abs, x)) * max(map(abs, y)) <= limit]


def span_certificate(nodes, h, w):
    """Return exact row rank and a polynomial vanishing on all points, if any."""
    width = (h + 2) * (w + 2)
    rows = {}
    for pair in nodes:
        row = evaluate(pair, h, w)
        for i in sorted(rows):
            if row[i]:
                pivot = rows[i]
                row = [pivot[i] * x - row[i] * y for x, y in zip(row, pivot)]
                factor = gcd(*row)
                if factor:
                    row = [x // factor for x in row]
        col = next((j for j, x in enumerate(row) if x), None)
        if col is not None:
            rows[col] = row
        if len(rows) == width:
            return dict(rank=width, width=width)
    v = [Fraction(int(i not in rows)) for i in range(width)]
    for i in sorted(rows, reverse=True):
        row = rows[i]
        v[i] = -sum(x * a for x, a in zip(row, v)) / row[i]
    scale = lcm(*(x.denominator for x in v))
    null = {i: int(x * scale) for i, x in enumerate(v) if x}
    assert null
    for node in nodes:
        data = evaluate(node, h, w)
        assert sum(data[i] * x for i, x in null.items()) == 0
    return dict(rank=len(rows), width=width, polynomial=null)


def certify(codes):
    bank = codes.reshape(128, 128, 9)
    tap = next(((c, proof[0]) for c in range(128)
                if (proof := minors(bank[:, c])[1])), None)
    if tap is None:
        return {"inconclusive": "no full tap minor found"}
    for index, g in enumerate(bank):
        common, identity = minors(g)
        if common != 1:
            continue
        limit, norm = height_limit(g)
        if limit <= 24:
            break
    else:
        return {"inconclusive": "no small primitive bound found"}

    pairs = candidates(limit)
    # The largest entry is at most 24^2. The dot has nine terms of weight <= 7.
    vectors = np.array([evaluate(pair, 1, 1) for pair in pairs], dtype=np.int64)
    assert np.abs(vectors).max() <= limit**2
    for g in bank:
        transformed = g @ vectors.T
        peak = np.abs(transformed).max(axis=0)
        divisor = np.gcd.reduce(np.abs(transformed), axis=0)
        keep = peak <= 127 * divisor
        pairs = [p for p, ok in zip(pairs, keep) if ok]
        vectors = vectors[keep]
    assert set(candidates(1)) <= set(pairs)
    assert span_certificate(candidates(1), 2, 2)["rank"] == 16
    ranks = {}
    for h, w in SHAPES:
        control = [((1, i), (1, j)) for i in range(h + 2) for j in range(w + 2)]
        assert span_certificate(control, h, w)["rank"] == len(control)
        ranks[f"{h}x{w}"] = span_certificate(pairs, h, w)
    return dict(input_rank=tap, primitive_filter=index, minors=identity,
                left_inverse_norm=norm, height=limit, tested=len(candidates(limit)),
                count=len(pairs), survivors=pairs, certificates=ranks,
                excludes=all(v["rank"] < v["width"] for v in ranks.values()))
