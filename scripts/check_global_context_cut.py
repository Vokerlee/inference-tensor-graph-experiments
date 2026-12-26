"""Verify the frozen smooth and BF16 predictions on a single global context operator."""

import argparse
import json
from dataclasses import dataclass
from fractions import Fraction as F
from hashlib import sha256
from math import comb, factorial, isqrt
from pathlib import Path

from global_context_source import load


N = 4096
ONE = 1 << 160
EPSILON = F(1, 10**6)


def ceil_div(x, y):
    return -((-x) // y)


@dataclass(frozen=True)
class Box:
    """Closed endpoints in units of 2^-160. Every operation rounds outward."""

    lo: int
    hi: int

    def __post_init__(self):
        if self.lo > self.hi:
            raise ValueError("inverted box")

    @classmethod
    def point(cls, x):
        if isinstance(x, cls):
            return x
        k = F(x) * ONE
        return cls(k.numerator // k.denominator, ceil_div(k.numerator, k.denominator))

    def __add__(self, value):
        y = Box.point(value)
        return Box(self.lo + y.lo, self.hi + y.hi)

    __radd__ = __add__

    def __neg__(self):
        return Box(-self.hi, -self.lo)

    def __sub__(self, value):
        return self + (-value)

    def __mul__(self, value):
        y = Box.point(value)
        p = (self.lo * y.lo, self.lo * y.hi, self.hi * y.lo, self.hi * y.hi)
        return Box(min(p) // ONE, ceil_div(max(p), ONE))

    __rmul__ = __mul__

    def __truediv__(self, value):
        y = Box.point(value)
        if y.lo <= 0:
            raise ValueError("denominator not certified positive")
        return self * Box(ONE**2 // y.hi, ceil_div(ONE**2, y.lo))

    def sqrt(self):
        if self.lo < 0:
            raise ValueError("negative square root")
        return Box(isqrt(self.lo * ONE), isqrt(self.hi * ONE) + 1)

    def relu(self):
        return Box(max(0, self.lo), max(0, self.hi))


def tanh(x):
    """Bound exp(2|x|) from a positive Taylor series with a geometric tail."""
    u = 2 * abs(x)
    shifts = 0
    while u > 1:
        u /= 2
        shifts += 1
    total, term = F(1), F(1)
    for k in range(1, 45):
        term *= u / k
        total += term
    e = Box(Box.point(total).lo, Box.point(total + F(2, factorial(45))).hi)
    for _ in range(shifts):
        e = e * e
    result = (e - 1) / (e + 1)
    return result if x >= 0 else -result


def bf16(x):
    """Round a signed integer in fixed units to the nearest BF16 value in those units."""
    step = 1 << max(160 - 133, abs(x).bit_length() - 8)
    q, remainder = divmod(abs(x), step)
    q += 2 * remainder > step or (2 * remainder == step and (q & 1))
    result = q * step
    if result >= (1 << (160 + 128)):
        raise ValueError("overflow")
    return -result if x < 0 else result


def pivot_columns(rows):
    a = [row.copy() for row in rows]
    selected = []
    for j in range(len(a[0])):
        i = len(selected)
        pivot = next((r for r in range(i, len(a)) if a[r][j]), None)
        if pivot is None:
            continue
        a[i], a[pivot] = a[pivot], a[i]
        for r in range(i + 1, len(a)):
            factor = a[r][j] / a[i][j]
            a[r] = [x - factor * y for x, y in zip(a[r], a[i])]
        selected.append(j)
        if len(selected) == len(a):
            break
    return selected


def dot(row, vector):
    return sum(x * y for x, y in zip(row, vector, strict=True))


def smooth(p):
    rows = p["mlp_add.fc1.weight"]
    differences = [[x - y for x, y in zip(row, rows[-1])] for row in rows[:-1]]
    score = p["conv_attn.weight"][0]
    final = p["mlp_add.fc2.weight"]
    first = [pivot_columns([v[j:j+32] for v in [score, *differences]]) for j in (0, 32)]
    last = [pivot_columns([list(row) for row in zip(*final[j:j+32])]) for j in (0, 32)]
    hidden = [sum(w) + b for w, b in zip(rows, p["mlp_add.fc1.bias"])]
    centered = [x - sum(hidden) / 8 for x in hidden]
    scale = Box.point(dot(centered, centered) / 8 + EPSILON).sqrt()
    gain, bias = p["mlp_add.norm.weight"], p["mlp_add.norm.bias"]
    affine = [Box.point(x * g) / scale + b for x, g, b in zip(centered, gain, bias)]
    active = [i for i, x in enumerate(affine) if x.lo > 0]
    strict = all(x.lo > 0 or x.hi < 0 for x in affine)
    ok = (all(len(c) == 8 for c in first + last) and all(gain) and strict
          and any(centered[i] for i in active))
    rank = min(7, len(active))
    return {
        "half_relative_input_pivots": first, "half_relative_output_pivots": last,
        "affine_millionths": [[x.lo * 10**6 // ONE, ceil_div(x.hi * 10**6, ONE)]
                              for x in affine],
        "active": active, "all_gains_nonzero": all(gain),
        "active_off_center": [i for i in active if centered[i]],
        "certified": ok,
        "channel_coefficient_lower": 2 * (N - 1) + 7 + rank if ok else None,
        "channel_coefficient_upper": 2 * (N - 1) + 14,
        "token_coefficient_upper": 15,
    }


def output_function(p):
    score = p["conv_attn.weight"][0]
    u = [F((-1)**i, 2) for i in range(32)]
    v = [F(1 if w >= 0 else -1, 2) for w in score[32:]]
    a, b = tanh(dot(score[:32], u)), tanh(dot(score[32:], v))
    first = p["mlp_add.fc1.weight"]
    base = [sum(row) + c for row, c in zip(first, p["mlp_add.fc1.bias"])]
    left, right = [dot(row[:32], u) for row in first], [dot(row[32:], v) for row in first]
    gain, bias = p["mlp_add.norm.weight"], p["mlp_add.norm.bias"]
    last = [[Box.point(w) for w in row] for row in p["mlp_add.fc2.weight"]]

    def outputs(distance, *, rounded=True):
        rho = F(N - 2 * distance, N)
        denom = a * b * rho + 1
        x, y = (a + b * rho) / denom, (b + a * rho) / denom
        z = [x * l + y * r + c for l, r, c in zip(left, right, base)]
        mean = sum(z) / 8
        m = [f - mean for f in z]
        divisor = (dot(m, m) / 8 + EPSILON).sqrt()
        h = [(f * g / divisor + offset).relu() for f, g, offset in zip(m, gain, bias)]
        for row, offset, delta in zip(last, p["mlp_add.fc2.bias"], u + v):
            add = dot(row, h) + offset
            for sign in (-1, 1):
                value = add + (1 + sign * delta)
                if rounded:
                    yield bf16(value.lo), bf16(value.hi)
                else:
                    yield value

    return outputs


def finite(p):
    outputs = output_function(p)
    anchor = list(outputs(0))
    counts, unresolved = [], []
    receipt = sha256()
    for d in range(512, N + 1, 2):
        bits = []
        ambiguous = False
        for (lo, hi), (ref_lo, ref_hi) in zip(outputs(d), anchor, strict=True):
            bits.append(hi < ref_lo or ref_hi < lo)
            ambiguous |= lo != hi or ref_lo != ref_hi
        receipt.update(bytes(bits))
        counts.append(sum(bits))
        if ambiguous:
            unresolved.append(d)
    confirmed = all(counts)
    volume = sum(comb(N, i) for i in range(512))
    diagonal = comb(N, N // 2)

    def floor_bound(batch):
        # Smallest integer B satisfying 2^B >= (diagonal / volume)^batch.
        return ((diagonal**batch - 1) // volume**batch).bit_length()

    return {
        "certified": confirmed, "distances": len(counts),
        "minimum_changed": min(counts), "number_of_local_outputs_tested": len(anchor),
        "first_minimum_distance": 512 + 2 * counts.index(min(counts)),
        "unresolved_count": len(unresolved), "first_unresolved": next(iter(unresolved), None),
        "changed_mask_sha256": receipt.hexdigest(),
        "lower_bits": floor_bound(1) if confirmed else None,
        "batch16_lower_bits": floor_bound(16) if confirmed else None,
        "batch16_lower_lines": ceil_div(floor_bound(16), 2048) if confirmed else None,
        "paired_bits_each_way": 36,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    params, receipt = load(args.local)
    result = {"source": receipt, "smooth": smooth(params), "finite": finite(params)}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(result["smooth"])
    print(result["finite"])


if __name__ == "__main__":
    main()
