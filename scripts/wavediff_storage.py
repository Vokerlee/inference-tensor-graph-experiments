"""Account for aligned WaveDiff detail storage and full-scan read boundaries."""

import argparse
import json
from itertools import product
from pathlib import Path

from haar_records import audit_codes
from wavediff_source import DIGESTS, REVISION, configurations, geometry


UNIT = 256  # bytes
RESERVATION = 2 * 2**20
GROUP = 64
FORMATS = {
    # records per independently decodable code, payload bits per code
    "plain": (1, 12),
    "single": (1, 11),
    "pair": (2, 21),
    "radix": (GROUP, (1232**GROUP - 1).bit_length()),
    "signed_inward": (1, 10),
}


def ceildiv(n, d):
    return (n + d - 1) // d


def place(side, channels, encoding, rows, header):
    """Use one scale and byte-align the end of each group of 64 triples."""
    block, bits = FORMATS[encoding]
    groups = side * (channels // GROUP)
    group_bytes = ceildiv(header + bits * (GROUP // block), 8)
    row_bytes = groups * group_bytes
    rows = min(rows, side)
    assert side % rows == 0
    units = ceildiv(rows * row_bytes, UNIT)
    # Replicate a single strip. Padding ends each strip, never a row inside it.
    starts = [i * row_bytes for i in range(rows)]
    touched = [
        (start // UNIT, (start + row_bytes - 1) // UNIT)
        for start in starts
    ]
    assert touched[-1][-1] + 1 == units
    reread = sum(last - first + 1 for first, last in touched)
    crossing = 0
    for start in range(0, rows * row_bytes * 8, group_bytes * 8):
        for offset in range(GROUP // block):
            first = start + header + offset * bits
            last = first + bits - 1
            crossing += int(first // (8 * UNIT) != last // (8 * UNIT))
    strips = side // rows
    return {
        "group_bytes": group_bytes,
        "row_bytes": row_bytes,
        "units": strips * units,
        "fresh_row_read_units": strips * reread,
        "split_codes": strips * crossing,
    }


def stack(levels, encoding, rows, header):
    parts = [place(side, width, encoding, rows, header) for side, width in levels]
    scans = sum(level["units"] for level in parts)
    # A single shared inverse table, one 16-bit slot per possible address.
    # A pair first splits into two single ranks. Mixed radix also emits single ranks.
    table = {"plain": 0, "signed_inward": 2048}.get(encoding, 4096)
    return {
        "encoding": encoding,
        "strip_rows": rows,
        "header_bits": header,
        "units": scans,
        "fresh_row_read_units": sum(level["fresh_row_read_units"] for level in parts),
        "bytes_free": RESERVATION - UNIT * scans,
        "bytes_free_with_one_table": RESERVATION - UNIT * scans - table,
        "split_codes": sum(level["split_codes"] for level in parts),
        "level_units": [level["units"] for level in parts],
    }


def choices(levels, layouts):
    """Find the least pairing for an aligned one-row layout by full enumeration."""
    modes = ("plain", "single", "pair")
    costs = {p["encoding"]: p["level_units"] for p in layouts
             if p["header_bits"] == 16 and p["strip_rows"] == 1}
    triples = [side**2 * width for side, width in levels]
    feasible = []
    for plan in product(modes, repeat=len(levels)):
        units = sum(costs[mode][i] for i, mode in enumerate(plan))
        if units * UNIT <= RESERVATION:
            paired = sum(count for mode, count in zip(plan, triples) if mode == "pair")
            coded = sum(count for mode, count in zip(plan, triples) if mode != "plain")
            feasible.append((paired, coded, units, plan))
    if not feasible:
        return None
    paired, coded, units, plan = min(feasible)
    return {"paired_triples": paired, "coded_triples": coded, "units": units, "plan": plan}


def evaluate(args):
    levels, ordinary = geometry(args)
    height = levels[0][0]
    layouts = [
        stack(levels, encoding, rows, header)
        for encoding, rows, header in product(FORMATS, (1, 2, 4, height), (0, 16))
    ]
    count = sum(side**2 * width for side, width in levels)
    for item in layouts:
        # A plain continuous scan transfers each occupied unit once.
        assert item["fresh_row_read_units"] >= item["units"]
        assert item["units"] * UNIT * GROUP * 8 >= count * (
            item["header_bits"] + GROUP * FORMATS[item["encoding"]][1]
            // FORMATS[item["encoding"]][0])
    return {
        "configuration": vars(args),
        "levels": levels,
        "triples": count,
        "ordinary_skip_values": ordinary,
        "ordinary_bf16_bytes": 2 * sum(ordinary),
        "layouts": layouts,
        "least_pairing_by_level": choices(levels, layouts),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", help="optional checkout of the pinned WaveDiff revision")
    args = parser.parse_args()
    runs = {item.dataset: evaluate(item) for item in configurations(args.source)}
    assert set(runs) == {"celeba_256", "celeba_512", "celeba_1024", "stl10", "lsun"}
    result = {
        "revision": REVISION,
        "digests": DIGESTS,
        "codes": audit_codes(),
        "bytes_per_unit": UNIT,
        "reservation_bytes": RESERVATION,
        "formats": FORMATS,
        "runs": runs,
    }
    Path("wavediff-storage.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
