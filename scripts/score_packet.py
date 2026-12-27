"""An exact receiver for an integer score lattice. No raw model needed."""

from collections import Counter
import math
from random import Random

import numpy as np


def exact_code(gap):
    """Eighth powers turn the real exponential comparison into integer tests."""
    left = 254 ** 8
    for value in range(127):
        right = ((2 * value + 1) ** 8) << gap
        if left < right or (left == right and value % 2 == 0):
            return value
    return 127


CODES = tuple(exact_code(i) for i in range(65))
LIMIT = len(CODES) - 1
TABLE = np.array(CODES, dtype=np.int64)


def packet(rows):
    assert len(rows) == 5 and all(len(row) == 128 for row in rows)
    top = [max(row) for row in rows]
    assert all(-(1 << 20) <= a < (1 << 20) for a in top)
    header = sum((a & ((1 << 21) - 1)) << (i * 21) for i, a in enumerate(top))
    words = []
    for key in range(128):
        packed = 0
        for row, maximum in reversed(list(zip(rows, top))):
            gap = min(LIMIT, maximum - row[key])
            packed = (packed << 6) + packed + gap
        assert packed < (1 << 31)
        words.append(packed | (((header >> key) & 1) << 31))
    return words


def div65(word):
    quotient, remainder = 0, 0
    for shift in range(30, -1, -6):
        group = (word >> shift) & 63
        borrow = int(group < remainder)
        quotient = (quotient << 6) + remainder - borrow
        remainder = group - remainder + 65 * borrow
    return quotient, remainder


def unpack(words):
    header = sum((word >> 31) << i for i, word in enumerate(words))
    assert not (header >> 105)
    maxima = []
    for i in range(5):
        value = (header >> (21 * i)) & ((1 << 21) - 1)
        maxima.append(value if value < (1 << 20) else value - (1 << 21))
    rows = [[] for _ in maxima]
    for word in words:
        digits = word & ((1 << 31) - 1)
        assert digits < 65 ** 5
        for row in rows[:-1]:
            q, r = div65(digits)
            assert (q, r) == divmod(digits, 65)
            row.append(r)
            digits = q
        rows[-1].append(digits)
    return maxima, rows


def alphabet_test():
    assert all(c == round(127 * 2 ** (-i / 8)) for i, c in enumerate(CODES))
    assert CODES[-2:] == (1, 0)
    counts = []
    probes = 0
    runs = Counter(CODES[:-1])
    for h in range(65):
        classes = {}
        for gap in range(65):
            key = tuple(CODES[min(64, gap + j)] for j in range(h + 1))
            classes[key] = gap
        assert len(classes) == 1 + sum(min(h + 1, n) for n in runs.values())
        counts.append(len(classes))
        for i, first in enumerate(classes):
            for second in list(classes)[i + 1:]:
                step = next(j for j in range(h + 1) if first[j] != second[j])
                low, high = sorted([first[step], second[step]])
                # Give the tested value two, all others one, apart from a unit
                # coefficient probe. Pick the tie side for either comparison.
                for threshold, inclusive in ((high, True), (low, False)):
                    probe = 1 - threshold
                    assert -127 <= probe <= 127

                    def observe(code):
                        numerator = 2 * code + 127 + probe
                        denominator = code + 127 + 1
                        return numerator >= denominator if inclusive else numerator > denominator

                    assert observe(low) != observe(high)
                    probes += 1
    assert counts[0] == 40 and counts[1] >= 42 and counts[63] == 65
    assert counts[1] ** (6 * 127) > 2 ** 4096
    assert 40 ** 6 <= 2 ** 32 and 65 ** 5 <= 2 ** 31
    return dict(response_sizes=counts, threshold_probes=probes)


def packet_test():
    rng = Random(20261227)
    top = [-(1 << 20), (1 << 20) - 1, -645160, 645160, 0]
    changes = Counter()
    for _ in range(32):
        rows = [[a] + [a - rng.randrange(90) for _ in range(127)] for a in top]
        encoded = packet(rows)
        maxima, gaps = unpack(encoded)
        assert maxima == top
        for s, a, g in zip(rows, top, gaps):
            assert [min(a - x, 64) for x in s] == g
            for shift in range(66):
                decoded = [CODES[min(64, shift + d)] for d in g]
                assert decoded == [round(127 * 2 ** ((x - a - shift) / 8)) for x in s]
                changes["cell_checks"] += len(s)
        bad = encoded.copy()
        bad[0] ^= 1 << 31
        changes["header_corruptions"] += unpack(bad)[0] != top
        bad = encoded.copy()
        bad[0] ^= 1
        changes["payload_corruptions"] += unpack(bad)[1] != gaps
    assert changes["header_corruptions"] == changes["payload_corruptions"] == 32
    return changes


def streaming_test():
    rng = Random(40127)
    digits = np.array([[1 if (n >> j) & 1 else -1 for j in range(6)]
                       for n in range(63)], dtype=np.int64)
    keys = np.repeat(digits * 32, 64, axis=0)
    scores = digits @ keys.T - np.tile(np.arange(64), 63)
    live = 192 - scores < 64
    assert np.all(live.sum(axis=0) == 1)
    assert np.array_equal((192 - scores)[live], np.tile(np.arange(64), 63))
    probes = 0
    for gap in range(64):
        advance = 63 - gap
        c = TABLE[np.minimum(64, np.arange(64) + advance)]
        assert c[gap] == 1 and not c[gap + 1:].any()
        for boundary in (-1, 1):
            # Two prefixes agree before gap. Select a suffix that sets the
            # first exactly at the boundary, and crosses it on the second.
            for old in (-127, 127):
                prefix = np.full(64, old)
                direction = 1 if old < 0 else -1
                needed = int(c.sum() * boundary - c @ prefix)
                high = round(needed / 127)
                tail = needed - 127 * high + boundary
                base, extra = divmod(high, 63)
                values = [boundary + base + (i < extra) for i in range(63)]
                assert max(map(abs, values + [tail])) <= 127
                total = int(c @ prefix) + 127 * sum(values) + tail
                cut = int(c.sum() + 63 * 127 + 1) * boundary
                assert total == cut
                prefix[gap] += direction
                assert int(c @ prefix) + 127 * sum(values) + tail == cut + direction
                probes += 1

    online_failures = 0
    for _ in range(64):
        levels = [rng.randrange(-86, 5) for _ in range(65)] + [12, 21]
        values = [rng.randrange(-127, 128) for _ in levels]
        state = {}
        top = levels[0]
        num = den = 0
        for s, v in zip(levels, values):
            if s > top:
                delta = s - top
                state = {g + delta: pair for g, pair in state.items() if g + delta < 64}
                num *= math.exp2(-delta / 8)
                den *= math.exp2(-delta / 8)
                top = s
            gap = top - s
            if gap < 64:
                count, total = state.get(gap, (0, 0))
                state[gap] = (count + 1, total + v)
                num += CODES[gap] * v
                den += CODES[gap]
        histogram = tuple(sum(CODES[g] * pair[j] for g, pair in state.items())
                          for j in (0, 1))
        codes = [round(127 * 2 ** ((s - max(levels)) / 8)) for s in levels]
        direct = sum(codes), sum(c * x for c, x in zip(codes, values))
        assert histogram == direct
        online_failures += abs(num / den - direct[1] / direct[0]) > 1e-10
    return dict(live_tokens=int(live.sum()), probes=probes, histogram_matches=64,
                rescaled_integer_mismatches=online_failures)
