"""Bounds for rational activation broadcasts with independent reader bases."""

from collections import Counter
from fractions import Fraction
from itertools import combinations_with_replacement, product

import numpy as np


READERS = 256
LANES = 128
STRIDE = 6
X_INF = (1, 0, 0)
Y_INF = (0, 1, 0)
TYPES = ((1, 1), (1, 2), (2, 1), (2, 2))


def multiply(left, right):
    """Polynomial product in two binary variables, within a 6 by 6 grid."""
    result = 0
    while right:
        digit = right & -right
        result ^= left << (digit.bit_length() - 1)
        right -= digit
    return result


def pack(code):
    return sum(((code >> (3 * i)) & 7) << (i * STRIDE) for i in range(3))


def degrees(poly):
    sites = [divmod(i, STRIDE) for i in range(poly.bit_length()) if (poly >> i) & 1]
    return tuple(map(max, zip(*sites)))


def factor_table():
    """Factor every nonzero pattern. Retain the missing degrees at infinity."""
    items = sorted((*degrees(pack(k)), pack(k)) for k in range(1, 512))
    factors = {1: ()}
    for x, y, poly in items[1:]:
        factors.setdefault(poly, ((x, y, poly),))
        for a, b, other in items[1:]:
            if (a, b, other) > (x, y, poly):
                break
            if a + x <= 2 and b + y <= 2:
                target = multiply(poly, other)
                parts = tuple(sorted(factors[poly] + factors[other]))
                assert factors.setdefault(target, parts) == parts
    result = [()]
    for code in range(1, 512):
        poly = pack(code)
        x, y = degrees(poly)
        parts = factors[poly] + (X_INF,) * (2 - x) + (Y_INF,) * (2 - y)
        restored = 1
        for _, _, value in parts:
            restored = multiply(restored, value or 1)
        assert restored == poly
        assert tuple(sum(f[i] for f in parts) for i in range(2)) == (2, 2)
        result.append(parts)
    return result


def pure_covers(primes, axis, degree, polys):
    """Which one-variable degree-two patterns can divide the same form?"""
    allowed = [f for f in primes if not f[1 - axis]]
    sets = set()
    for n in range(degree + 1):
        for factors in combinations_with_replacement(allowed, n):
            if sum(f[axis] for f in factors) != degree:
                continue
            word = Counter(factors)
            sets.add(tuple(Counter(p) <= word for p in polys))
    return np.array(sorted(sets), dtype=np.int64)


def single_word_caps(table, counts):
    """Upper bound on the number of readers whose pattern divides one word."""
    primes = sorted(set(f for parts in table for f in parts))
    pure = {}
    mixed = {}
    for code, parts in enumerate(table[1:], 1):
        x = tuple(sorted(f for f in parts if not f[1]))
        y = tuple(sorted(f for f in parts if not f[0]))
        crossed = [f for f in parts if f[0] and f[1]]
        if not crossed:
            assert (x, y) not in pure
            pure[x, y] = code
        else:
            # One mandatory factor per pattern. Ignore the identity of a second.
            fixed = min(crossed)
            demand = (sum(f[0] for f in x), sum(f[1] for f in y), len(crossed))
            mixed.setdefault(fixed, []).append((code, demand))
    xs, ys = (sorted({key[i] for key in pure}) for i in range(2))
    pure_weights = counts[:, [[pure[x, y] for y in ys] for x in xs]]
    rows = [pure_covers(primes, 0, n, xs) for n in range(6)]
    cols = [pure_covers(primes, 1, n, ys) for n in range(6)]
    best = np.zeros(len(counts), dtype=np.int64)
    for nums in product(range(6), range(3), range(3), range(3)):
        dx, dy = [5 - sum(t[i] * n for t, n in zip(TYPES, nums)) for i in range(2)]
        if min(dx, dy) < 0:
            continue
        scores = (rows[dx] @ pure_weights @ cols[dy].T).max(axis=(1, 2))
        for kind, n in zip(TYPES, nums):
            if not n:
                continue
            candidates = []
            for key, records in mixed.items():
                if key[:2] != kind:
                    continue
                ids = [code for code, (a, b, q) in records
                       if a <= dx and b <= dy and q <= sum(nums)]
                candidates.append(counts[:, ids].sum(axis=1))
            scores += np.sort(np.stack(candidates), axis=0)[-n:].sum(axis=0)
        best = np.maximum(best, scores)
    return best


def rank_prices(cap, active, score):
    """Find nonnegative prices per message and per unit of factor weight."""
    # Eight dimensions allow at least 128 distinct nonzero binary vectors.
    limits = []
    for rank in range(1, 9):
        words = (1 << rank) - 1
        h = min(LANES, cap * words)
        limits.append((h, min(4 * h, 10 * words), rank))
    prices = {(Fraction(0), Fraction(0))}
    for x, y, z in limits:
        prices.add((Fraction(z, x), Fraction(0)))
        prices.add((Fraction(0), Fraction(z, y)))
        for a, b, c in limits:
            det = x * b - y * a
            if det:
                prices.add((Fraction(z * b - y * c, det), Fraction(x * c - z * a, det)))
    feasible = [(p, q) for p, q in prices if min(p, q) >= 0
                and all(p * x + q * y <= z for x, y, z in limits)]
    p, q = max(feasible, key=lambda pair: (pair[0] * active + pair[1] * score, pair))
    assert p * LANES + q * 4 * LANES <= 8
    for r in range(1, LANES + 1):
        size = min(LANES, cap * (2**r - 1))
        assert p * size + q * min(size * 4, 10 * (2**r - 1)) <= r
    return p, q


def min_width(active, score, cap):
    for rank in range(9):
        n = (1 << rank) - 1
        if active <= cap * n and score <= 10 * n:
            return rank
    raise AssertionError("invalid factor degree budget")


def paired_width(active, score, cap):
    """Two simultaneous budgets. Permit any assignment of active readers."""
    costs = []
    for r, s in product(range(9), repeat=2):
        words = [(1 << t) - 1 for t in (r, s)]
        readers = [min(LANES, cap * n) for n in words]
        units = [min(4 * h, 10 * n) for h, n in zip(readers, words)]
        if sum(readers) >= active and sum(units) >= score:
            costs.append(r + s)
    return min(costs)


def primitive_codes(weights):
    # Remove common powers of two before reducing modulo two.
    gcd = np.gcd.reduce(np.abs(weights), axis=2, keepdims=True)
    bits = (weights // np.maximum(gcd, 1)) % 2
    return bits @ (1 << np.arange(9))


def stats(table, codes):
    factors = {f for code in codes for f in table[code]}
    return {
        "active": int(np.count_nonzero(codes)),
        "degrees": sum(a + b for a, b, _ in factors),
        "largest": sum((a, b) == (2, 2) for a, b, _ in factors),
    }


def certify(weights):
    assert weights.shape == (256, 64, 3, 3) and np.abs(weights).max() <= 7
    peaks = np.abs(weights).sum(axis=(1, 2, 3)) * 7
    assert 0 < peaks.min() <= peaks.max() <= 32767
    table = factor_table()
    codes = primitive_codes(weights.reshape(256, 64, 9)).T
    counts = np.stack([np.bincount(row, minlength=512) for row in codes])
    caps = single_word_caps(table, counts)
    assert np.all(caps >= counts[:, 1:].max(axis=1))
    records = []
    total = Fraction()
    for row, cap in zip(codes, caps.tolist()):
        all_rows = stats(table, row)
        active = all_rows["active"]
        score = all_rows["degrees"]
        assert cap > 0
        p, q = rank_prices(cap, active, score)
        bound = p * active + q * score
        total += bound
        parts = []
        for panel in np.split(row, 2):
            s = stats(table, panel)
            s["width"] = min_width(s["active"], s["degrees"], cap)
            s["largest_only"] = ((s["largest"] + 1) // 2).bit_length()
            parts.append(s)
        records.append({
            **all_rows, "single_word_cap": cap, "native": parts,
            "any_pair": paired_width(active, score, cap),
            "message_price": str(p), "degree_price": str(q), "two_issues": str(bound),
        })
    summary = {
        "peak_direct": int(peaks.max()),
        "zero_filters": int(counts[:, 0].sum()),
        "native": [sum(r["native"][i]["width"] for r in records) for i in range(2)],
        "largest_only": [sum(r["native"][i]["largest_only"] for r in records) for i in range(2)],
        "any_pair": sum(r["any_pair"] for r in records),
        "flexible_per_issue": str(total / 2),
        "flexible_floor": int(total // 2),
        "price_margin": str(total / 2 - 256),
        "word_cap_range": [int(caps.min()), int(caps.max())],
        "degree_range": [min(r["degrees"] for r in records), max(r["degrees"] for r in records)],
    }
    return {"channels": records, "summary": summary}
