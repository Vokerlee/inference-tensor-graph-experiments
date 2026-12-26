"""Verify the frozen cross projections and finite accumulator line bounds."""

import argparse
import json
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from struct import iter_unpack, unpack

from global_context_source import REVISION, read_span


KEY = "stages.0.0.conv3_1x1.conv.weight"
POSITIONS = 4096
LINE_BITS = 256 * 8
CHANNELS = 64
OUTPUTS = 256
PRIME = 65537


def projection(local):
    length, = unpack("<Q", read_span(0, 8, local))
    header = read_span(8, length, local)
    specs = json.loads(header)
    if KEY not in specs:
        raise ValueError([name for name in specs if name.startswith("stages.0.0.")])
    spec = specs[KEY]
    if spec["dtype"] != "F32" or spec["shape"] != [OUTPUTS, CHANNELS, 1, 1]:
        raise ValueError(spec)
    start, end = spec["data_offsets"]
    if end - start != OUTPUTS * CHANNELS * 4:
        raise ValueError("unexpected FP32 range")
    offset = 8 + length + start
    raw = read_span(offset, end - start, local)
    values = [Fraction(x) for x, in iter_unpack("<f", raw)]
    return [values[i:i + CHANNELS] for i in range(0, len(values), CHANNELS)], {
        "revision": REVISION,
        "key": KEY,
        "header_sha256": sha256(header).hexdigest(),
        "offset": offset,
        "length": len(raw),
        "sha256": sha256(raw).hexdigest(),
    }


def quantize(row):
    scale = max(map(abs, row))
    return [round(127 * x / scale) if scale else 0 for x in row]


def minor(rows):
    """Track independent original rows over a prime field with odd modulus."""
    work = [[x.numerator * pow(x.denominator, -1, PRIME) % PRIME for x in row]
            for row in rows]
    indices = list(range(len(rows)))
    selected = 0
    determinant = 1
    for j in range(len(rows[0])):
        k = next((i for i in range(selected, len(rows)) if work[i][j]), None)
        if k is None:
            continue
        indices[selected], indices[k] = indices[k], indices[selected]
        work[selected], work[k] = work[k], work[selected]
        pivot = work[selected][j]
        determinant = determinant * pivot % PRIME
        inverse = pow(pivot, -1, PRIME)
        for i in range(selected + 1, len(work)):
            factor = work[i][j] * inverse % PRIME
            for col in range(j, len(rows[0])):
                work[i][col] = (work[i][col] - factor * work[selected][col]) % PRIME
        selected += 1
    complete = selected == len(rows[0])
    return {
        "columns": len(rows[0]),
        "rank_lower": selected,
        "row_order_in_half": indices[:selected],
        "minor_mod_prime": determinant if complete else None,
        "certified": complete,
    }


def cross_checks(matrix):
    left = [row[CHANNELS // 2:] for row in matrix[:OUTPUTS // 2]]
    right = [row[:CHANNELS // 2] for row in matrix[OUTPUTS // 2:]]
    return {"at_A": minor(left), "at_B": minor(right)}


def lines(bits):
    return (bits + LINE_BITS - 1) // LINE_BITS


def transfers(bits):
    # A public anchor removes an arbitrary constant update at each output owner.
    half = CHANNELS // 2
    slot = half * bits
    tokens = POSITIONS // 2
    maximum_mass = tokens * ((1 << 16) - 1)
    maximum_numerator = maximum_mass * ((1 << bits) - 1)
    summary = maximum_mass.bit_length() + CHANNELS * maximum_numerator.bit_length()
    broadcast = CHANNELS * 8
    split_swap = 2 * lines(tokens * slot)
    return {
        "input_bits": bits,
        "maximum_absolute_accumulator": 127 * CHANNELS * ((1 << bits) - 1 + 128),
        "channel_lower": lines(2 * (POSITIONS - 1) * slot),
        "channel_upper": 2 * lines(POSITIONS * slot),
        "token_lower": lines(2 * (tokens - 1) * slot),
        "token_swap": split_swap,
        "partial_summary_bits": summary,
        "update_reply_bits": broadcast,
        "token_upper": split_swap + lines(summary) + lines(broadcast),
        "replication_if_needed": 2 * lines(OUTPUTS // 2 * CHANNELS * 8),
        "direct_return_int32": 2 * lines(tokens * (OUTPUTS // 2) * 32),
    }


def check(local):
    weights, receipt = projection(local)
    codes = [quantize(row) for row in weights]
    raw = cross_checks(weights)
    w8 = cross_checks(codes)
    real_ok = all(item["certified"] for item in raw.values())
    finite_ok = all(item["certified"] for item in w8.values())
    traffic = [transfers(bits) for bits in (4, 8)] if finite_ok else []
    return {
        "receipt": receipt,
        "prime": PRIME,
        "dyadic": raw,
        "w8": w8,
        "w8_signed_row_major_sha256": sha256(bytes(
            x % 256 for row in codes for x in row
        )).hexdigest(),
        "real_coefficient_interval": [
            (POSITIONS - 1) * CHANNELS, POSITIONS * CHANNELS
        ] if real_ok else None,
        "line_bits": LINE_BITS,
        "positions": POSITIONS,
        "transfers": traffic,
        "predictions_confirmed": real_ok and finite_ok and all(
            t["channel_lower"] == t["channel_upper"] == channel
            and t["token_lower"] == token
            and t["token_upper"] - token <= 3
            for t, channel, token in zip(traffic, (512, 1024), (256, 512), strict=True)
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, help="Local model.safetensors instead of HTTP")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(check(args.weights), indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
