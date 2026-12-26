"""Evaluate the frozen shared-input TAESD block on a complete dependency cone."""

from __future__ import annotations

import argparse
import json
import math
import struct
from fractions import Fraction as F
from functools import cache
from hashlib import sha256
from pathlib import Path

from check_taesd_receiver import REVISION, quantize, read
from check_window_frontier import require


STAGES = (0, 2, 4)
WIDTH = 64
LEVEL = F(7, 4)
OFFSETS = [(d, 0) for d in (-3, -2, -1, 1, 2, 3)] + [(0, d) for d in (-3, -2, -1, 1, 2, 3)]
LAST = Path("reports/statistics/2026-12-26-taesd-receiver/certificate.json")


def load(local):
    """Fetch six bounded ranges. Recheck the previously used pair by digest."""
    expected = json.loads(LAST.read_text())["source"]
    n, = struct.unpack("<Q", read(0, 8, local))
    header = read(8, n, local)
    require(expected["revision"] == REVISION and
            expected["header_sha256"] == sha256(header).hexdigest(), "checkpoint header")
    specs = json.loads(header)
    receipt, layers = {}, []
    for idx in STAGES:
        arrays = []
        for field in ("weight", "bias"):
            name = f"18.conv.{idx}.{field}"
            info = specs[name]
            shape = [64, 64, 3, 3] if field == "weight" else [64]
            require(info["shape"] == shape and info["dtype"] == "F32", name)
            start, end = info["data_offsets"]
            require(end - start == 4 * math.prod(shape), name)
            payload = read(8 + n + start, end - start, local)
            digest = sha256(payload).hexdigest()
            if idx == 4:
                require(digest == expected[field]["sha256"], "last layer")
            receipt[name] = {"sha256": digest, "bytes": len(payload)}
            arrays.append(tuple(F(x) for x, in struct.iter_unpack("<f", payload)))
        layers.append(tuple(arrays))
    return layers, receipt


def floor_exponent(x: F) -> int:
    k = x.numerator.bit_length() - x.denominator.bit_length()
    return k - (x < F(2) ** k)


@cache
def rn(x: F, width: int = 24) -> F:
    if not x:
        return x
    step = F(2) ** (max(-126, floor_exponent(abs(x))) + 1 - width)
    answer = round(x / step) * step
    require(abs(answer) < 2**128, "overflow")
    return answer


@cache
def digits(taps, limit):
    peak = max(map(abs, taps))
    e = max(-127, floor_exponent(peak / limit) if peak else -127)
    e += peak > limit * F(2) ** e
    step = F(2) ** e
    require(e <= 127 and peak <= limit * step, "ceiling")
    return tuple(round(x / step) for x in taps), step


def make_convolution(weights, biases, index):
    params = [(*quantize(weights[576 * i:576 * (i + 1)]), bias)
              for i, bias in enumerate(biases)]

    @cache
    def apply(window):
        taps = tuple(value for channel in zip(*window) for value in channel)
        q, step = digits(taps, 7 if index == 0 else 15)
        result = []
        for row, scale, bias in params:
            dot = sum(a * b for a, b in zip(row, q))
            z = rn(bias + dot * (scale * step))
            result.append(z if index == 4 else rn(max(F(0), z), 8))
        return tuple(result)

    return apply


def center(layers, offset=None, pulse=0):
    """A 7x7 square shrinks to 5, 3 and 1. No artificial intermediate padding."""
    early = (LEVEL,) + (F(1, 4),) * 63
    image = [[(pulse,) * WIDTH if offset == (y, x) else early
              for x in range(-3, 4)] for y in range(-3, 4)]
    for layer in layers:
        n = len(image) - 2
        image = [[layer(tuple(image[y + j][x + i] for j in range(3) for i in range(3)))
                  for x in range(n)] for y in range(n)]
    return image[0][0]


def early_domain():
    words = [F(struct.unpack(">f", struct.pack(">I", u << 16))[0])
             for u in range(0x3E01, 0x3EC0)]
    require(len(words) == 191 and all(F(1, 8) < x < F(3, 8) for x in words), "early words")
    require(all(round(4 * x) == 1 for x in words), "early quantized digit")
    return [[LEVEL]] + [words] * 63


@cache
def deliver(z, skip):
    return rn(max(F(0), rn(z + skip)), 8)


def tables(vector, domain):
    return [[deliver(z, x) for x in inputs] for z, inputs in zip(vector, domain)]


def proof_counts(product: int):
    interior = 1024 - 6
    m = 3 * (interior - 2)
    raster_sites = 3 * interior
    bands = (interior - 1) // 3
    # Lower rational bound on log2(K) for conservative integer replay counts.
    factor = 4096
    lower = (product**factor).bit_length() - 1

    def repeats(n, steps, bits):
        if not lower:
            return 0
        return max(0, n * steps - (bits * steps * factor // lower))

    bits = (product**m - 1).bit_length()
    comparisons = {}
    for kib in (84, 128):
        budget = kib * 8192
        comparisons[kib] = dict(excluded=bits > budget,
                                any_order=repeats(m, 1, budget),
                                raster=repeats(raster_sites, bands, budget))
    return {"site_alphabet": str(product), "bits_per_site": math.log2(product),
            "interior_side": interior, "all_order_sites": m, "raster_bands": bands,
            "minimum_bits": bits, "minimum_full_bytes": (bits + 7) // 8,
            "thresholds_kib": comparisons}


def evaluate(local):
    layers, receipt = load(local)
    ops = [make_convolution(*layer, index) for index, layer in zip(STAGES, layers)]
    domain = early_domain()
    baseline = center(ops)
    answers = tables(baseline, domain)
    counts = [len(set(values)) for values in answers]
    tests = []
    for offset in OFFSETS:
        for pulse in (LEVEL, -LEVEL):
            other = center(ops, offset, pulse)
            changed = tables(other, domain)
            witnesses = [c for c, (a, b) in enumerate(zip(answers, changed))
                         if all(x != y for x, y in zip(a, b))]
            tests.append({"offset": offset, "sign": 1 if pulse > 0 else -1,
                          "witnesses": len(witnesses), "first": min(witnesses, default=None),
                          "pre_add": [str(v) for v in other]})
    missing = [d for d in OFFSETS if not any(t["witnesses"] for t in tests if t["offset"] == d)]
    removed = tables(baseline, [[F(0)] for _ in domain])
    return {"source": receipt, "baseline": [str(v) for v in baseline],
            "per_lane": counts, "without_skip": math.prod(len(set(v)) for v in removed),
            "tests": tests, "missing_offsets": missing,
            "bound": None if missing else proof_counts(math.prod(counts))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.local)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(result["missing_offsets"], result["bound"])


if __name__ == "__main__":
    main()
