"""Read the pinned TAESD block and test separation after the BF16 residual."""

from __future__ import annotations

import argparse
import json
import struct
from dataclasses import dataclass
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
from urllib.request import Request, urlopen

from check_window_frontier import binary32, require


REVISION = "614f76814bbe30edbe2e627ace1c2234c81a2c0e"
URL = f"https://huggingface.co/madebyollin/taesd/resolve/{REVISION}/taesd_decoder.safetensors"
LAYER = "18.conv.4"
CHANNELS = 64
PRIME = 65537
STEPS = tuple(F(2) ** e for e in range(-5, 0))


def read(start: int, n: int, local: Path | None) -> bytes:
    require(start >= 0 and 0 < n <= 256 * 1024, "range", start, n)
    if local:
        with local.open("rb") as stream:
            stream.seek(start)
            block = stream.read(n)
    else:
        span = f"bytes={start}-{start + n - 1}"
        request = Request(URL, headers={"Range": span, "Accept-Encoding": "identity"})
        with urlopen(request, timeout=45) as response:
            actual = response.headers.get("Content-Range", "")
            require(response.status == 206 and actual.startswith(span.replace("=", " ") + "/"),
                    "server must return the requested range only", response.status, actual)
            block = response.read(n + 1)
    require(len(block) == n, "unexpected response size")
    return block


def parameters(local: Path | None):
    length, = struct.unpack("<Q", read(0, 8, local))
    header = read(8, length, local)
    specs = json.loads(header)
    prefix = next((p for p in ("", "decoder.") if p + LAYER + ".weight" in specs), None)
    require(prefix is not None, "decoder mapping", sorted(specs)[-10:])
    shapes = {f"18.conv.{i}.weight": [64, 64, 3, 3] for i in (0, 2, 4)}
    shapes.update({"19.weight": [3, 64, 3, 3], LAYER + ".bias": [64]})
    for key, shape in shapes.items():
        require(specs[prefix + key]["shape"] == shape, key)
    require(not any(k.startswith(prefix + "18.skip.") for k in specs), "nonidentity skip")
    receipt = {"revision": REVISION, "prefix": prefix, "shapes": shapes,
               "header_bytes": 8 + length, "header_sha256": sha256(header).hexdigest()}
    arrays = []
    for field in ("weight", "bias"):
        entry = specs[prefix + LAYER + "." + field]
        lo, hi = entry["data_offsets"]
        data = read(8 + length + lo, hi - lo, local)
        fmt = {"F32": "<f", "F16": "<e"}[entry["dtype"]]
        values = [F(x) for x, in struct.iter_unpack(fmt, data)]
        require(len(values) == (64 * 64 * 9 if field == "weight" else 64), field)
        receipt[field] = {"offset": 8 + length + lo, "bytes": len(data),
                          "dtype": entry["dtype"], "sha256": sha256(data).hexdigest()}
        arrays.append(values)
    return arrays[0], arrays[1], receipt


def quantize(weights: list[F]) -> tuple[list[int], F]:
    scale = binary32(max(map(abs, weights)) / 127)
    return [min(127, max(-127, round(x / scale))) for x in weights], scale


def rank(rows: list[list[int]], tap: int) -> int:
    basis = {}
    for row in rows:
        values = row[tap::9]
        for j, value in enumerate(values):
            if not value % PRIME:
                continue
            if j not in basis:
                factor = pow(value, -1, PRIME)
                basis[j] = [(x * factor) % PRIME for x in values]
                break
            values[:] = [(x - value * y) % PRIME for x, y in zip(values, basis[j])]
    return len(basis)


def offsets(weights: list[int]) -> tuple[int, int, int]:
    """Lowest longest run. Bit i denotes a reachable offset from the minimum."""
    anchor = min(range(64), key=lambda i: abs(weights[i]))
    rest = weights[:anchor] + weights[anchor + 1:]
    base = 15 * (weights[anchor] + sum(min(x, 0) for x in rest))
    bits = 1
    for w in rest:
        for power in (1, 2, 4, 8):
            bits |= bits << (power * abs(w))

    # powers[k] marks all possible starts of a run of 2**k integers.
    powers = [bits]
    while more := powers[-1] & (powers[-1] >> (1 << (len(powers) - 1))):
        powers.append(more)
    length = 1 << (len(powers) - 1)
    starts = powers.pop()
    for k in reversed(range(len(powers))):
        if extended := starts & (powers[k] >> length):
            starts = extended
            length += 1 << k
    first = base + (starts & -starts).bit_length() - 1
    return anchor, first, first + length - 1


def ceil_bf16(x: F) -> F:
    require(x > 0, "positive skip required")
    e = x.numerator.bit_length() - x.denominator.bit_length()
    e -= x < F(2) ** e
    step = F(2) ** max(e - 7, -133)
    return -(-x // step) * step


@dataclass(frozen=True)
class Case:
    tap: int
    exponent: int
    anchor: int
    low: int
    high: int
    z_min: int
    z_max: int

    def scaled(self, scale: F) -> F:
        return scale * F(2) ** self.exponent


def cases(row: list[int]):
    for tap in range(9):
        anchor, lo, hi = offsets(row[tap::9])
        other = [w for i, w in enumerate(row) if i % 9 != tap]
        neg = sum(min(w, 0) for w in other)
        pos = sum(max(w, 0) for w in other)
        for e in range(-5, 0):
            q = round(F(57, 128) / F(2) ** e)
            yield Case(tap, e, anchor, lo, hi, q * neg, q * pos)


def margins(case: Case, scale: F, bias: F, skip: F):
    """Sufficient strict inequalities in exact rational arithmetic."""
    step = case.scaled(scale)
    low = bias + step * (case.z_min + case.low)
    high = bias + step * (case.z_max + case.high)
    dot = max(abs(low), abs(high))
    first = dot / 2**24 + F(2) ** -150
    added = max(abs(low + skip), abs(high + skip)) + first
    second = added / 2**24 + F(2) ** -150
    upper = max(F(0), high + skip + first + second)
    require(max(dot, added, upper, skip) < 2**126, "range")
    error = first + second + upper / 256 + F(2) ** -134
    # A nonpositive lower endpoint needs only a strictly positive rounded high.
    # Otherwise ReLU leaves both arguments unchanged.
    positive = bias + skip + step * (case.z_min + case.high)
    return min(case.high - case.low - 2 * error / step,
               (positive - first - second - F(2) ** -134) / step)


def certify(weights, biases, receipt):
    early = [F(0)] + [F(n * 4 + side, 128) for n in range(1, 15) for side in (-1, 1)]
    profiles = {tuple(round(x / s) for s in STEPS) for x in early}
    require(len(profiles) == 29 and all(15 * s <= 8 for s in STEPS), "input alphabet")
    rows, filters = [], []
    for index, bias in enumerate(biases):
        row, scale = quantize(weights[index * 576:(index + 1) * 576])
        rows.append(row)
        tests = list(cases(row))
        least = min(bias + c.scaled(scale) * (c.z_min + c.high) for c in tests)
        skip = ceil_bf16(max(F(0), -least) + 4 * scale)
        gaps = [margins(c, scale, bias, skip) for c in tests]
        worst = tests[gaps.index(min(gaps))]
        filters.append({
            "scale": str(scale), "skip": str(skip), "min_gap_units": float(min(gaps)),
            "worst": [worst.tap, worst.exponent],
            "needs_exact_check": [[c.tap, c.exponent] for c, g in zip(tests, gaps) if g <= 0],
            "intervals": [[c.anchor, c.low, c.high] for c in tests[::5]],
        })
    return {
        "source": receipt, "profiles": len(profiles), "cases": len(filters) * 45,
        "enclosed": 2880 - sum(len(row["needs_exact_check"]) for row in filters),
        "corner_ranks": [rank(rows, tap) for tap in (0, 2, 6, 8)],
        "filters": filters,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = certify(*parameters(args.local))
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print({k: v for k, v in result.items() if k != "filters"})


if __name__ == "__main__":
    main()
