"""Fixed-width group records for signed, dyadic W8A4 and a BF16 bypass."""

from bisect import bisect_right
from dataclasses import dataclass
from itertools import combinations


MASKS = tuple(tuple(combinations(range(4), z)) for z in range(5))
OFFSET_BITS = (0, 7, 7, 6, 6, 5, 5, 5)
LABELS = 28


def threshold(exponent, half_units):
    """Magnitude index of half_units * 2**(exponent - 1), including subnormals."""
    k = half_units.bit_length() - 1
    biased = exponent + k + 126
    if biased <= 0:
        return half_units << (exponent + 132)
    return ((biased - 1) << 7) + (half_units << (7 - k))


def magnitude_units(magnitude):
    """Integer in units of the least positive BF16 subnormal."""
    exponent, fraction = divmod(magnitude, 128)
    return fraction if exponent == 0 else (128 + fraction) << (exponent - 1)


def site_exponent(words):
    peak = magnitude_units(max(word & 0x7fff for word in words))
    if peak > 8 << 133:
        raise ValueError("outside [-8, 8]")
    return max(-127, ((peak + 6) // 7 - 1).bit_length() - 133)


def first_index(exponent, digit, up):
    """Locate the label's first word using endpoint inclusion under ties-to-even."""
    if not up:
        return threshold(exponent, 2 * digit - 1) + digit % 2
    distance = (digit & -digit).bit_length()
    return threshold(exponent, 2 * digit) + 1 - ((digit >> distance) & 1)


def split(word, exponent):
    sign, magnitude = divmod(word, 1 << 15)
    value = magnitude_units(magnitude)
    shift = exponent + 133
    digit, fraction = divmod(value, 1 << shift)
    midpoint = 1 << (shift - 1)
    digit += fraction > midpoint or (fraction == midpoint and digit % 2)
    if not digit:
        return None, (sign << 14) | magnitude
    distance = (digit & -digit).bit_length()
    tie_up = (digit >> distance) & 1
    center = digit << shift
    up = int(value > center or (value == center and tie_up))
    label = 14 * sign + 2 * (digit - 1) + up
    return label, magnitude - first_index(exponent, digit, up)


def parts(label):
    sign, rest = divmod(label, 14)
    return sign, (rest >> 1) + 1, rest & 1


def join(label, offset, exponent):
    if label is None:
        return ((offset >> 14) << 15) | (offset & 0x3fff)
    sign, digit, up = parts(label)
    return (sign << 15) | (first_index(exponent, digit, up) + offset)


def tap(label, distance):
    if label is None or distance >= 4:
        return 0
    sign, digit, up = parts(label)
    answer, residual = divmod(digit, 1 << distance)
    twice = 2 * residual
    if twice == 1 << distance:
        answer += up
    elif twice > 1 << distance:
        answer += 1
    return -answer if sign else answer


@dataclass(frozen=True)
class Region:
    zeros: int
    digit: int
    first: int
    limit: int
    excess: int
    widths: tuple


def regions(extra_bits):
    """Subdivide the three-zero region by magnitude to avoid wasting labels."""
    first = 0
    for z, masks in enumerate(MASKS):
        for digit in (range(1, 8) if z == 3 else (0,)):
            width = OFFSET_BITS[digit] if digit else 7
            widths = tuple(tuple(15 if i in mask else width for i in range(4))
                           for mask in masks)
            excess = max(0, sum(widths[0]) - extra_bits)
            patterns = 4 if digit else LABELS ** (4 - z)
            limit = first + ((len(masks) * patterns) << excess)
            yield Region(z, digit, first, limit, excess, widths)
            first = limit


class Record:
    """A first field for every possible tap and a suffix for bitwise recovery."""

    def __init__(self, first_bits, extra_bits):
        self.first_bits = first_bits
        self.extra_bits = extra_bits
        self.table = tuple(regions(extra_bits))
        self.ends = tuple(row.limit for row in self.table)
        self.lookup = {(row.zeros, row.digit): row for row in self.table}
        if self.ends[-1] > 1 << first_bits:
            raise ValueError("insufficient first field")

    def rank(self, labels, fragment):
        mask = tuple(i for i, label in enumerate(labels) if label is None)
        nonzero = [v for v in labels if v is not None]
        digit = parts(nonzero[0])[1] if len(mask) == 3 else 0
        row = self.lookup[len(mask), digit]
        mi = MASKS[len(mask)].index(mask)
        rank = mi
        for label in nonzero:
            if digit:
                sign, _, up = parts(label)
                rank = 4 * rank + 2 * sign + up
            else:
                rank = LABELS * rank + label
        return row.first + (rank << row.excess) + fragment, row, mi

    def unrank(self, first):
        index = bisect_right(self.ends, first)
        if index == len(self.table) or first < 0:
            raise ValueError("unassigned first field")
        row = self.table[index]
        rank, fragment = divmod(first - row.first, 1 << row.excess)
        labels = []
        for _ in range(4 - row.zeros):
            if row.digit:
                rank, pair = divmod(rank, 4)
                value = 14 * (pair >> 1) + 2 * (row.digit - 1) + (pair & 1)
            else:
                rank, value = divmod(rank, LABELS)
            labels.append(value)
        mask = MASKS[row.zeros][rank]
        values = tuple(None if i in mask else labels.pop() for i in range(4))
        return values, fragment, row.widths[rank]

    def encode(self, words, exponent):
        labels, offsets = zip(*(split(w, exponent) for w in words))
        base, row, mi = self.rank(labels, 0)
        widths = row.widths[mi]
        payload = 0
        for offset, bits in zip(offsets, widths):
            assert 0 <= offset < 1 << bits
            payload = (payload << bits) | offset
        payload <<= max(0, self.extra_bits - sum(widths))
        fragment, suffix = divmod(payload, 1 << self.extra_bits)
        return base + fragment, suffix

    def digits(self, first, distance):
        labels, _, _ = self.unrank(first)
        return tuple(tap(label, distance) for label in labels)

    def decode(self, first, suffix, exponent):
        labels, fragment, widths = self.unrank(first)
        payload = (fragment << self.extra_bits) | suffix
        remaining = max(self.extra_bits, sum(widths))
        words = []
        for label, bits in zip(labels, widths):
            remaining -= bits
            offset = (payload >> remaining) & ((1 << bits) - 1)
            words.append(join(label, offset, exponent))
        return tuple(words)
