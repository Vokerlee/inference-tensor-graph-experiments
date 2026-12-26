"""Audit the fixed TAESD prediction with exact determinants and endpoint tests."""

from __future__ import annotations

import argparse
import json
import struct
from fractions import Fraction as F
from pathlib import Path

from audit_window_frontier import determinant
from check_taesd_receiver import parameters
from check_window_frontier import require


# Cover all dyadic quantities in the selected FP32 filter, including
# multiplication by the smallest tested step. One unit is 2**-160.
BITS = 160
UNIT = 1 << BITS


def units(value: F) -> int:
    k = value * UNIT
    require(k.denominator == 1, "fixed-point grid")
    return int(k)


def rounded(x: int, precision: int) -> int:
    """Return rounded value on the same integer grid, including subnormals."""
    drop = max(abs(x).bit_length() - precision, BITS - 125 - precision)
    floor, residual = divmod(x, 1 << drop)
    half = 1 << (drop - 1)
    result = (floor + (residual > half or (residual == half and floor % 2))) << drop
    require(abs(result) < UNIT << 128, "overflow")
    return result


def decode_bf16(index: int) -> int:
    exponent, tail = divmod(index, 128)
    if not exponent:
        return tail << (BITS - 133)
    return (128 + tail) << (BITS + exponent - 134)


def first_bf16(target: int) -> int:
    lo, hi = 0, 0x7F7F
    while lo < hi:
        mid = (lo + hi) // 2
        if decode_bf16(mid) < target:
            lo = mid + 1
        else:
            hi = mid
    require(decode_bf16(lo) >= target, "skip overflow")
    return decode_bf16(lo)


def native_row(values: list[F]) -> tuple[list[int], int]:
    peak = float(max(map(abs, values)))
    scale, = struct.unpack("<f", struct.pack("<f", peak / 127))
    s = units(F(scale))
    # Verify the rounded scale via neighboring FP32 words, using the
    # exact quotient. The divisor is odd, so there is no midpoint tie.
    word, = struct.unpack("<I", struct.pack("<f", scale))
    for other in (word - 1, word + 1):
        alt, = struct.unpack("<f", struct.pack("<I", other))
        exact = F(peak) / 127
        require(abs(F(scale) - exact) < abs(F(alt) - exact), "scale")
    digits = []
    for value in values:
        q, r = divmod(units(value), s)
        q += 2 * r > s or (2 * r == s and q % 2)
        digits.append(max(-127, min(127, q)))
    return digits, s


def longest(coefficients: list[int]) -> list[int]:
    """Full 16-way expansion and a left-to-right scan in increasing dot order."""
    anchor = min((abs(w), i) for i, w in enumerate(coefficients))[1]
    origin = 15 * coefficients[anchor]
    bits = 1
    for i, w in enumerate(coefficients):
        if i == anchor:
            continue
        origin += min(0, 15 * w)
        new = 0
        for digit in range(16):
            new |= bits << (abs(w) * digit)
        bits = new
    support = bin(bits)[:1:-1]
    longest_run = max(support.split("0"), key=len)
    start = origin + support.index(longest_run)
    return [anchor, start, start + len(longest_run) - 1]


def verify_case(step: int, bias: int, skip: int, a: int, b: int, low: int, high: int):
    def answer(j):
        dot = rounded(step * j + bias, 24)
        added = rounded(dot + skip, 24)
        return rounded(max(0, added), 8)

    # On a whole interval [u,v], the largest left endpoint is at v
    # and the smallest right endpoint is at u. Otherwise subdivide.
    work, leaves = [(a, b)], 0
    while work:
        u, v = work.pop()
        if answer(v + low) < answer(u + high):
            leaves += 1
            continue
        if u == v:
            return u, leaves
        mid = (u + v) // 2
        work.extend(((mid + 1, v), (u, mid)))
    return None, leaves


def audit(cert, local):
    weights, biases, receipt = parameters(local)
    require(receipt == cert["source"], "different source")
    rows, failures = [], []
    tests = offsets = intervals = 0
    for channel, item in enumerate(cert["filters"]):
        bias = units(biases[channel])
        length = 64 * 9
        row, scale = native_row(weights[channel * length:(channel + 1) * length])
        rows.append(row)
        require(scale == units(F(item["scale"])), "scale", channel)
        work = []
        for tap in range(9):
            vector = [row[9 * i + tap] for i in range(64)]
            anchor, low, high = longest(vector)
            require([anchor, low, high] == item["intervals"][tap], "reachable", channel, tap)
            rest = [v for i, v in enumerate(row) if i % 9 != tap]
            for distance, q in enumerate((14, 7, 4, 2, 1)):
                step = scale >> (5 - distance)
                require(step << (5 - distance) == scale, "step")
                a = sum(min(0, q * w) for w in rest)
                b = sum(max(0, q * w) for w in rest)
                work.append((tap, distance - 5, step, a, b, low, high))
        minimum = min(bias + step * (a + hi) for _, _, step, a, _, _, hi in work)
        skip = first_bf16(max(0, -minimum) + 4 * scale)
        require(skip == units(F(item["skip"])), "skip", channel)
        for tap, e, step, a, b, low, high in work:
            witness, count = verify_case(step, bias, skip, a, b, low, high)
            tests += 1
            offsets += b - a + 1
            intervals += count
            if witness is not None:
                failures.append([channel, tap, e, witness])
    require(len(rows) == 64 and tests == 2880, "test count")
    dets = [determinant([row[tap::9] for row in rows]) for tap in (0, 2, 6, 8)]
    require([d % 65537 != 0 for d in dets] == [r == 64 for r in cert["corner_ranks"]],
            "incompatible ranks")
    return {"cases": tests, "integer_backgrounds_in_cases": offsets,
            "strict_intervals": intervals, "determinants": dets,
            "all_nonsingular": all(dets), "failed_cases": failures}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=Path)
    parser.add_argument("--certificate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(json.loads(args.certificate.read_text()), args.local)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print({k: v for k, v in result.items() if k != "determinants"})


if __name__ == "__main__":
    main()
