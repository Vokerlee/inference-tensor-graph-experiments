"""Independently replay the shared-input cones on a dyadic integer grid."""

from __future__ import annotations

import argparse
import json
import math
from fractions import Fraction as F
from functools import cache
from pathlib import Path

from audit_taesd_receiver import UNIT, decode_bf16, native_row, rounded, units
from check_taesd_shared import load
from check_window_frontier import require


def rounded_quotient(n: int, step: int) -> int:
    q, rem = divmod(abs(n), step)
    q += rem * 2 > step or (rem * 2 == step and (q & 1))
    return q if n >= 0 else -q


def operator(kernel, bias, level):
    rows = []
    for i, b in enumerate(bias):
        w, s = native_row(kernel[576 * i:576 * (i + 1)])
        # Tap-major instead of the channel-major reference.
        rows.append(([digit for t in range(9) for digit in w[t::9]], s, units(b)))
    limit = 7 if level == 0 else 15

    @cache
    def run(values):
        peak = max(abs(x) for x in values)
        # Find the smallest exponent by comparisons on the fixed-point grid.
        step = UNIT >> 127
        while step * limit < peak:
            step *= 2
        q = [rounded_quotient(x, step) for x in values]
        require(max(map(abs, q)) <= limit, "digit overflow")
        output = []
        for w, scale, b in rows:
            dot = sum(x * y for x, y in zip(q, w))
            product, remainder = divmod(dot * scale * step, UNIT)
            require(remainder == 0, "integer grid")
            raw = rounded(b + product, 24)
            output.append(rounded(max(0, raw), 8) if level < 2 else raw)
        return tuple(output)

    return run


def trace_center(ops, probe=None, sign=1):
    anchor = UNIT * 7 // 4
    regular = (anchor,) + (UNIT // 4,) * 63
    new = (sign * anchor,) * 64

    @cache
    def query(stage, y, x):
        if not stage:
            return new if (y, x) == probe else regular
        window = tuple(lane for yy in (y - 1, y, y + 1) for xx in (x - 1, x, x + 1)
                       for lane in query(stage - 1, yy, xx))
        return ops[stage - 1](window)

    return query(3, 0, 0)


def output(z, x):
    return rounded(max(0, rounded(z + x, 24)), 8)


def validate(result, local):
    params, receipt = load(local)
    require(result["source"] == receipt, "input changed")
    ops = [operator(w, b, i) for i, (w, b) in enumerate(params)]
    words = [x for x in map(decode_bf16, range(0x7F80)) if UNIT < 8 * x < 3 * UNIT]
    require(len(words) == 191 and all(rounded_quotient(x, UNIT // 4) == 1 for x in words),
            "aliased inputs")
    lanes = [[7 * UNIT // 4]] + [words] * 63
    base = trace_center(ops)
    require(base == tuple(units(F(x)) for x in result["baseline"]), "baseline")
    counts = [len({output(v, x) for x in candidates}) for v, candidates in zip(base, lanes)]
    require(counts == result["per_lane"], "response counts")
    # Replace the complete homogeneous input by all other early lane levels.
    # The first-stage responses must not change in the absence of the skip.
    first = ops[0](((7 * UNIT // 4,) + (UNIT // 4,) * 63) * 9)
    for value in words:
        require(ops[0](((7 * UNIT // 4,) + (value,) * 63) * 9) == first, "first stage")
    require(result["without_skip"] == 1, "bypass control")

    tested = {}
    for trial in result["tests"]:
        pos = tuple(trial["offset"])
        key = pos, trial["sign"]
        changed = trace_center(ops, *key)
        require(changed == tuple(units(F(x)) for x in trial["pre_add"]), key)
        witnesses = [c for c in range(64)
                     if not any(output(base[c], x) == output(changed[c], x) for x in lanes[c])]
        require(len(witnesses) == trial["witnesses"] and
                min(witnesses, default=None) == trial["first"], key)
        tested[key] = len(witnesses)
    expected = {(y, x) for y in range(-3, 4) for x in range(-3, 4) if (x == 0) != (y == 0)}
    require(set(tested) == {(p, s) for p in expected for s in (-1, 1)}, "probe grid")
    failures = sorted(p for p in expected if not (tested[p, -1] or tested[p, 1]))
    require(failures == sorted(map(tuple, result["missing_offsets"])), "delays")
    if not failures:
        k = math.prod(counts)
        proof = result["bound"]
        require(k == int(proof["site_alphabet"]), "product")
        size = k**3048
        bits = proof["minimum_bits"]
        require(2**(bits - 1) < size <= 2**bits, "exact bit count")
        for kib, control in proof["thresholds_kib"].items():
            budget = int(kib) * 8192
            require(control["excluded"] == (size > 2**budget), kib)
            for name, sites, bands in (("any_order", 3048, 1), ("raster", 3054, 339)):
                # Conservative per-band rationals bound the aggregate without
                # exponentiating to hundreds of millions of bits.
                demand = control[name]
                if demand:
                    floor_bits = (k**8192).bit_length() - 1
                    require((sites * bands - demand + 1) * floor_bits >
                            8192 * budget * bands, "insufficient lower bound", name)
    return {"pre_add_vectors_verified": 1 + len(tested),
            "anchor_and_free_inputs_per_vector": sum(map(len, lanes)),
            "invariant_channels": counts.count(1), "variable_channels": 64 - counts.count(1),
            "minimum_witness_lanes_per_probe": min(tested.values()),
            "missing_offsets": failures}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=Path)
    parser.add_argument("--certificate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    audit = validate(json.loads(args.certificate.read_text()), args.local)
    args.output.write_text(json.dumps(audit, indent=2) + "\n")
    print(audit)


if __name__ == "__main__":
    main()
