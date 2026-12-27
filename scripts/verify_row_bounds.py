"""Audit finite receiver claims directly with integer dot products."""

from fractions import Fraction
from itertools import combinations_with_replacement, product
from random import Random

import numpy as np

from normalized_rows import corrected_numerator, projected_grid, round_total, two_choices


def arbitrary_decoders():
    records = []
    for n, cap in [(2, 1), (2, 3), (3, 2), (3, 3), (4, 3)]:
        domain = np.asarray(list(product(range(-cap, cap + 1), repeat=n)), dtype=np.int64)
        hard = np.array([2 * cap] + [1] * (n - 1))
        answer = domain @ hard
        # The best arbitrary decoder returns the midpoint on each fiber.
        minimum_width = int(np.ptp(answer))
        worst_zero = int(answer.max())
        for row in domain:
            dot = domain @ row
            worst_zero = min(worst_zero, int(answer[dot == 0].max()))
            order = np.argsort(dot)
            first = np.r_[0, 1 + np.flatnonzero(np.diff(dot[order]))]
            targets = answer[order]
            widths = np.maximum.reduceat(targets, first) - np.minimum.reduceat(targets, first)
            minimum_width = min(minimum_width, int(widths.max()))

        radius = Fraction(minimum_width, 4 * cap * int(hard.sum()))
        assert radius == Fraction(n - 1, 2 * (2 * cap + n - 1))
        assert worst_zero >= cap * (n - 1)
        records.append(dict(n=n, cap=cap, row_column_pairs=len(domain)**2,
                            minimum_width=minimum_width, zero_peak=worst_zero, radius=str(radius)))
    return records


def sorted_rows(n, total, maximum):
    if n == 1:
        if total <= maximum:
            yield (total,)
        return
    for first in range((total + n - 1) // n, min(total, maximum) + 1):
        for rest in sorted_rows(n - 1, total - first, first):
            yield (first, *rest)


def total_law(n, cap, budget):
    def term(j, total):
        return Fraction(j * (n - j), n * total)

    fixed = max(term(j, budget) for j in range(1, min(n // 2, budget) + 1))
    lane = max(term(j, cap + j) for j in range(1, n // 2 + 1))
    return max(fixed, lane)


def sum_controls():
    records = []
    for n in range(2, 6):
        for cap in range(n - 1, n + 2):
            # Sorting both sides cannot enlarge L1 error. This enumerates
            # every ordered shape of the codes, not just rounded candidates.
            codes = np.array([row[::-1] for row in combinations_with_replacement(
                range(cap + 1), n) if sum(row)], dtype=np.int64)
            sums = codes.sum(axis=1)
            inputs = list(sorted_rows(n, 24, 24))
            for total in range(1, n * cap + 1):
                for j in range(1, min(total, n // 2) + 1):
                    inputs.append((n * total - (n - 1) * j,) + (j,) * (n - 1))
            for budget in range(1, n * cap + 1):
                bound = total_law(n, cap, budget)
                witness = False
                active = sums <= budget
                for weights in inputs:
                    mass = sum(weights)
                    target = np.asarray(weights) * sums[:, None]
                    diff = np.abs(mass * codes - target).sum(axis=1)
                    margin = 2 * bound.numerator * mass * sums - diff * bound.denominator
                    assert margin[active].max() >= 0
                    witness |= bool(margin[active].max() == 0)
                    chosen = round_total(weights, cap, budget)
                    denominator = sum(chosen)
                    assert 0 < denominator <= budget and max(chosen) <= cap
                    loss = sum(abs(c * mass - x * denominator)
                               for c, x in zip(chosen, weights, strict=True))
                    assert loss * bound.denominator <= 2 * mass * denominator * bound.numerator
                assert witness
            records.append(dict(n=n, cap=cap, rows=len(inputs), code_shapes=len(codes),
                                budgets=n * cap))
    return records


def corrected_error(weights, codes, cap):
    """Exact L1 bound and an independently realizable signed column."""
    n, mass = len(weights), sum(weights)
    defects = [n * cap * x - (n * c + cap - sum(codes)) * mass
               for x, c in zip(weights, codes, strict=True)]
    assert sum(defects) == 0
    values = [cap if e >= 0 else -cap for e in defects]
    numerator, _ = corrected_numerator(codes, values, cap)
    target = sum(v * w for v, w in zip(values, weights, strict=True))
    assert n * cap * target - numerator * mass == cap * sum(map(abs, defects))
    return Fraction(sum(map(abs, defects)), 2 * n * cap * mass)


def integer_paths():
    n, cap = 128, 127
    rng = Random(2317)
    high = [0] * 4
    mutations = 0
    choices = [0, 0]
    peak = dict(two=Fraction(), sorted=Fraction())
    projected = [2 * i + 1 for i in range(n)]
    projected[0] += 2 * n * (cap - n // 2)
    rows = [projected, [1] * n, [1] + [0] * (n - 1), [2 * cap] + [1] * (n - 1)]
    for exponent in [3, 7, 15, 23]:
        scale = 2**exponent
        row = ([1] * 3 + [scale - 3] + [scale + 1] * 3 + [2 * scale - 3]) * (n // 8)
        row[0] += (cap - 3 * n // 8) * (2 * scale)
        rows.append(row)
    for _ in range(1024):
        rows.append([rng.randrange(65536) for _ in range(n)])

    for weights in rows:
        two, index = two_choices(weights, cap)
        choices[index] += 1
        for key, codes in [('two', two), ('sorted', projected_grid(weights, cap))]:
            assert 0 <= min(codes) <= max(codes) <= cap
            assert sum(codes) <= 254
            loss = corrected_error(weights, codes, cap)
            peak[key] = max(peak[key], loss)
            mean = n * cap
            for column in [[cap] * n, [rng.randint(-cap, cap) for _ in range(n)]]:
                numerator, bits = corrected_numerator(codes, column, cap)
                high = [max(x, y) for x, y in zip(high, bits, strict=True)]
                centered = [n * v - sum(column) for v in column]
                check = sum(c * x for c, x in zip(codes, centered, strict=True)) + cap * sum(column)
                assert check == numerator
                missing = n * sum(c * v for c, v in zip(codes, column, strict=True))
                mutations += int(missing != numerator)
                if column == [cap] * n:
                    assert numerator == mean * cap

    assert all(choices) and mutations
    assert all(a <= b for a, b in zip(high, [32258, 16256, 127, 2**23 - 1], strict=True))
    assert peak["sorted"] == Fraction(16, 127)
    assert 0 <= Fraction(18, 127) - peak["two"] < Fraction(1, 10**6)
    return dict(rows=len(rows), choices=choices, max_absolute=high, broken_outputs=mutations,
                checked_outputs=4 * len(rows), ratios={k: str(v) for k, v in peak.items()})


def audit():
    return dict(collisions=arbitrary_decoders(), totals=sum_controls(), paths=integer_paths())
