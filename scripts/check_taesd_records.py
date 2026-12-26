"""Audit the nonnegative dyadic records and full-grid TAESD schedules."""

from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path

from window_stripe import nearest, units


SIDE = 1024
LANES = 64
LINE = 256
BUDGET = 68 * 1024
# Two lines for an arbitrary unaligned record, one input, one accumulator,
# one for skip and final output, one for scale, scalar temporaries and control.
WORK = 6 * LINE


def label(x: int, shift: int) -> int:
    digit = nearest(x, shift)
    if not digit:
        return 0
    special = (digit & -digit).bit_length()
    return digit * 2 + nearest(x, shift + special) - (digit >> special)


def recover(code: int, distance: int) -> int:
    digit = code >> 1
    if not digit:
        return 0
    if (digit & -digit).bit_length() == distance:
        return (digit >> distance) + (code & 1)
    return nearest(digit, distance)


def alphabet(limit: int) -> dict:
    """Check all allowed site scales, even those forced by other lanes."""
    labels = set()
    tested = 0
    top = 1 if limit == 7 else 0
    for word in range(0x4101):  # positive BF16, including 0 and 8
        x = units(word)
        f, = struct.unpack(">f", struct.pack(">I", word << 16))
        for e in range(-127, top + 1):
            shift = 133 + e
            if x > limit << shift:
                continue
            code = label(x, shift)
            assert 0 <= code < 1 << (limit.bit_length() + 1)
            labels.add(code)
            # At the last checked distance every subsequent result is zero.
            for d in range(limit.bit_length() + 2):
                assert recover(code, d) == round(math.ldexp(f, -e - d))
            tested += 1
    assert len(labels) == 2 * limit + 1
    return {"limit": limit, "lane_and_site_scale_pairs": tested, "labels": len(labels)}


def schedule(record: int, split: bool, keep: int, budget: int) -> dict:
    """Tags stand for packed records. Check every ring read, including the drain."""
    n = SIDE
    mid = n // 2
    bands = [(0, mid), (mid, n)] if split else [(0, n)]
    seam = [None] * (2 * keep)
    visits = bytearray(n * n)
    deliveries = bytearray(n * n)
    capacity = 0
    for part, (first, end) in enumerate(bands):
        left, right = max(first - 1, 0), min(n, end + 1)
        pitch = right - left
        ring = [None] * (2 * pitch + 3)
        capacity = max(capacity, len(ring))
        for y in range(n):
            for x in range(left, right):
                position = y * n + x
                if part and y < keep and x <= mid:
                    tag = seam[2 * y + x - mid + 1]
                else:
                    visits[position] += 1
                    tag = position
                    if not part and y < keep and mid - 1 <= x <= mid:
                        seam[2 * y + x - mid + 1] = tag
                ring[(y * pitch + x - left) % len(ring)] = tag
                for cy in range(max(y - 1, 0), y + (y == n - 1)):
                    for cx in range(max(x - 1, first), min(end, x + (x == n - 1))):
                        deliveries[cy * n + cx] += 1
                        for j in range(max(cy - 1, 0), min(n, cy + 2)):
                            for i in range(max(cx - 1, 0), min(n, cx + 2)):
                                slot = (j * pitch + i - left) % len(ring)
                                assert ring[slot] == j * n + i

    assert deliveries.count(1) == n * n and min(visits) == 1 and max(visits) <= 2
    repeats = visits.count(2)
    assert repeats == (2 * (n - keep) if split else 0)
    lines = math.ceil((capacity + len(seam)) * record / LINE)
    assert lines * LINE + WORK <= budget
    return {"budget_bytes": budget, "record_bytes": record, "ring": capacity,
            "seam_records": len(seam), "payload_lines": lines, "work_bytes": WORK,
            "deliveries": sum(deliveries), "input_visits": sum(visits),
            "repeats": repeats, "peak_bytes": lines * LINE + WORK}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    small, large = (1 + LANES * bits // 8 for bits in (4, 5))
    ring = 2 * (SIDE // 2 + 1) + 3
    keep = ((BUDGET - WORK) // large - ring) // 2
    exposed_lanes = (2 * SIDE - 8) * LANES
    # Integer comparison avoids a floating-point decision at the threshold.
    bits = pow(29, exposed_lanes).bit_length()
    assert bits > 8 * BUDGET
    result = {
        "alphabets": [alphabet(q) for q in (7, 15)],
        "conditional_minimum_bits": bits,
        "Q7_single": schedule(small, False, 0, BUDGET),
        "Q15_replay": schedule(large, True, keep, BUDGET),
        "Q15_single": schedule(large, False, 0, 84 * 1024),
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
