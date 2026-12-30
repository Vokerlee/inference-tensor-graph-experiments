"""Small integer circuits for a four-by-four output block."""

from dataclasses import dataclass

MODULUS = 65535
MODES = "PPSSPPS"
WIDTHS = {"P": 7, "S": 8}


@dataclass
class Lane:
    """One lane of an add/subtract unit. Modular divisions are wire rotations."""

    modular: bool
    operations: int = 0

    def add(self, a, b, sign=1):
        self.operations += 1
        value = a + sign * b
        if self.modular:
            return value % MODULUS
        assert -127 <= value <= 127
        return value


def rotate(x, bits):
    assert 0 <= x < MODULUS
    return (x >> bits) | ((x & ((1 << bits) - 1)) << (16 - bits))


def encode(line, mode):
    lane = Lane(False)
    op = lane.add
    x0, x1, x2, x3, x4, x5 = line
    if mode == "S":
        result = []
        for i in (0, 2):
            a, b, c, d = line[i:i + 4]
            result.extend((op(a, c, -1), op(c, b), op(c, b, -1), op(d, b, -1)))
        assert lane.operations == 8
        return result
    assert mode == "P"
    u, v = op(x1, x3), op(x2, x4)
    a, b = op(x1, x3, -1), op(x2, x4, -1)
    result = [op(x0, x4, -1), op(x5, x1, -1), op(u, v), op(u, v, -1),
              a, b, op(a, b)]
    assert lane.operations == 9
    return result


def weights(taps, mode):
    a, b, c = taps
    if mode == "S":
        return [a, a + b + c, a - b + c, c] * 2
    assert mode == "P"
    return [a, c, a + b + c, a - b + c, a - c, b, a - b - c]


def decode(line, mode):
    lane = Lane(True)
    op = lane.add
    if mode == "S":
        result = []
        for i in (0, 4):
            first, pos, neg, last = line[i:i + 4]
            result.extend((op(first, rotate(op(pos, neg), 1)),
                           op(last, rotate(op(pos, neg, -1), 1))))
        assert lane.operations == 8
        return result
    assert mode == "P"
    first, last, u, v, a, b, c = line
    odd, even = rotate(op(u, v), 2), rotate(op(u, v, -1), 2)
    real = rotate(op(a, b), 1)
    imag = rotate(op(op(c, a, -1), b), 1)
    result = [op(first, op(even, imag, -1)), op(odd, real),
              op(even, imag), op(last, op(odd, real, -1))]
    assert lane.operations == 11
    return result


def transform(matrix, function):
    vertical = [function(column, "P") for column in zip(*matrix)]
    transformed = []
    for row, mode in zip(zip(*vertical), MODES, strict=True):
        transformed.extend(function(row, mode))
    assert len(transformed) == 52 and max(map(abs, transformed)) <= 127
    return transformed


def reconstruct(dots):
    horizontal = []
    start = 0
    for mode in MODES:
        stop = start + WIDTHS[mode]
        horizontal.append(decode(dots[start:stop], mode))
        start = stop
    vertical = [decode(column, "P") for column in zip(*horizontal)]
    return [x if x <= 32767 else x - MODULUS for row in zip(*vertical) for x in row]


def fold(value):
    """Signed dot to odd residue using an unsigned low part and signed high part."""
    assert abs(value) <= 128 * 127**2
    total = (value & 65535) + (value >> 16)
    if total < 0:
        total += MODULUS
    if total >= MODULUS:
        total -= MODULUS
    assert total == value % MODULUS
    return total


def exact_block(channels):
    direct = [0] * 16
    dots = [0] * 52
    for patch, kernel in channels:
        x = transform(patch, encode)
        w = transform(kernel, weights)
        for i in range(52):
            dots[i] += x[i] * w[i]
        for i in range(4):
            for j in range(4):
                direct[4 * i + j] += sum(patch[i + u][j + v] * kernel[u][v]
                                           for u in range(3) for v in range(3))
    assert max(map(abs, direct)) <= 32767
    assert reconstruct(list(map(fold, dots))) == direct
    return max(map(abs, dots))


def quantize(value):
    q, remainder = divmod(value, 256)
    increment = remainder > 128 or (remainder == 128 and q % 2 == 1)
    return min(127, max(0, q + increment))


def check_arithmetic():
    assert __debug__
    for source in range(36):
        for tap in range(9):
            patch = [[int(6 * i + j == source) for j in range(6)] for i in range(6)]
            kernel = [[int(3 * i + j == tap) for j in range(3)] for i in range(3)]
            exact_block([(patch, kernel)])
    peaks = []
    for sign in (-1, 1):
        patch = [[15 * sign] * 6 for _ in range(6)]
        kernel = [[1] * 3 for _ in range(3)]
        peaks.append(exact_block([(patch, kernel)] * 128))
    assert min(peaks) > MODULUS
    for x in range(-65536, 65536):
        assert quantize(x) == max(0, min(127, round(x / 256)))
    # Four equal values in each of two columns with opposite signs.
    try:
        transform([[16, 0, -16, 0, 0, 0] for _ in range(6)], encode)
    except AssertionError:
        pass
    else:
        raise AssertionError("peak-16 overflow was missed")
    return dict(basis=324, wrapped_peak=max(peaks), rounding=131072,
                peak_16_rejected=True)
