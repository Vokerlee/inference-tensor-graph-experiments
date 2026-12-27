"""Exact integer projection programs for late power-of-two scales."""

from dataclasses import dataclass
from functools import cache

TRIPLES = (
    (0, 2, 4), (1, 3, 5), (0, 2, 6), (1, 3, 7),
    (0, 4, 7), (1, 5, 6), (3, 4, 7), (2, 5, 6),
)


def digits(word: int, width: int) -> tuple[int, ...]:
    """Shift the original finite BF16 significand, avoiding double rounding."""
    exponent = (word >> 7) & 255
    mantissa = (word & 127) + (128 if exponent else 0)
    sign = -1 if word >> 15 else 1
    result = []
    for t in range(width):
        divisor = 1 << (134 + t - max(1, exponent))
        quotient, rest = divmod(mantissa, divisor)
        up = 2 * rest > divisor or (2 * rest == divisor and quotient & 1)
        result.append(sign * (quotient + int(up)))
    return tuple(result)


def determinant(columns):
    a, b, c = columns
    return (a[0] * (b[1] * c[2] - b[2] * c[1])
            - a[1] * (b[0] * c[2] - b[2] * c[0])
            + a[2] * (b[0] * c[1] - b[1] * c[0]))


def solve(columns, target):
    """Solve a three-coordinate unimodular system by column replacement."""
    det = determinant(columns)
    if abs(det) != 1:
        raise ValueError("the correction triple is not unimodular")
    return tuple(
        det * determinant(columns[:i] + (target,) + columns[i + 1:])
        for i in range(3)
    )


@dataclass(frozen=True)
class Projection:
    pivots: tuple[int, int, int] = (0, 2, 4)
    subtract_six: bool = False

    def observe(self, f):
        bits = [x - sum(f[i + 1:]) for i, x in enumerate(f)]
        a, b, c = (bits[i] for i in self.pivots)
        return a, b - int(self.subtract_six) * bits[6], c

    @cache
    def column(self, index):
        return self.observe([int(i == index) for i in range(8)])

    @cache
    def record_table(self):
        """Use a fixed 15- or 21-entry table, independent of the data."""
        middle = (-1, 0, 1) if self.subtract_six else (0, 1)
        return tuple(sorted({
            (s * a, s * b, s * c) for s in (-1, 1)
            for a in (0, 1) for b in middle for c in (0, 1)
        }))

    @cache
    def corrections(self, positions, code):
        target = self.record_table()[code]
        values = solve(tuple(self.column(t) for t in positions), target)
        result = [0] * 8
        for t, value in zip(positions, values, strict=True):
            result[t] = value
        return tuple(result)

    def prepare(self, f, positions):
        code = self.record_table().index(self.observe(f))
        residual = self.corrections(positions, code)
        products = tuple(f[t] - residual[t] for t in range(8) if t not in self.pivots)
        return products, code

    def combine(self, products):
        """The same linear solve is valid on a single digit or an accumulated sum."""
        remaining = iter(products)
        result = [0 if i in self.pivots else next(remaining) for i in range(8)]
        target = tuple(-x for x in self.observe(result))
        values = solve(tuple(self.column(t) for t in self.pivots), target)
        for t, value in zip(self.pivots, values, strict=True):
            result[t] = value
        return result


def streaming_digits(f, group):
    """Three native INT4 operands and one signed correction record."""
    fine, middle, high, last = f
    a = middle - last if group == 2 else high
    b = middle - high if group == 3 else last
    return (fine, a, b), middle - high - last


def pack(a, b):
    if not (-32768 <= a < 32768 and -32768 <= b < 32768):
        raise OverflowError("signed pair does not fit one word")
    return (a & 65535) | ((b & 65535) << 16)


def unpack(word):
    def signed(half):
        return half - 65536 if half >= 32768 else half

    return signed(word & 65535), signed(word >> 16)
