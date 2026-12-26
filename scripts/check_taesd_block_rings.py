"""Audit one common input schedule for three legal TAESD block layouts."""

import argparse
import json
from pathlib import Path


SIDE = 1024
LINE = 256
RAW = 128
CODE = 41
WORK_LINES = 6


def lines(records, size):
    return (records * size + LINE - 1) // LINE


def schedule(n):
    """Pull complete spatial packets in order, filling predecessor rings on demand."""
    count = n * n
    window_size = 2 * n + 3
    source_size = 3 * n + 4
    rings = [[None] * window_size for _ in range(3)]
    source = [None] * source_size
    filled = [0] * 4
    ages = [0] * 4
    reads = [0] * 3

    def fill(level, through):
        while filled[level] <= through:
            at = filled[level]
            if level == 0:
                source[at % source_size] = at
            else:
                y, x = divmod(at, n)
                bot = min(n - 1, y + 1)
                right = min(n - 1, x + 1)
                fill(level - 1, bot * n + right)
                inputs = rings[level - 1]
                for r in range(max(0, y - 1), bot + 1):
                    for c in range(max(0, x - 1), right + 1):
                        i = r * n + c
                        age = filled[level - 1] - 1 - i
                        assert age >= 0 and inputs[i % window_size] == i
                        if level == 1:
                            assert source[i % source_size] == i
                        ages[level - 1] = max(ages[level - 1], age)
                        reads[level - 1] += 1
            if level == 3:
                assert source[at % source_size] == at
                ages[3] = max(ages[3], filled[0] - 1 - at)
            else:
                rings[level][at % window_size] = at
            filled[level] += 1

    fill(3, count - 1)
    assert filled == [count] * 4 and reads == [(3 * n - 2)**2] * 3
    assert ages == [window_size - 1] * 3 + [source_size - 1]
    return {"visits_by_stage": filled, "nonpadding_taps_by_stage": reads,
            "max_lags": ages, "window_records": window_size, "skip_records": source_size}


def compare(trace):
    # The verifier checks the larger set of tags once. Each layout pays
    # only for the arrays it actually uses. No verifier tags live on-chip.
    coded = lines(trace["window_records"], CODE)
    skip = lines(trace["skip_records"], RAW)
    sites = trace["visits_by_stage"][0]
    taps = trace["nonpadding_taps_by_stage"][0]
    plans = {
        "separate": (3, True, 0, CODE),
        "shared_raw": (2, True, 0, RAW),
        "external_skip": (3, False, sites, CODE),
    }
    out = {}
    for name, (buffers, retained, repeats, width) in plans.items():
        total = buffers * coded + retained * skip + WORK_LINES
        out[name] = {
            "coded_rings": buffers, "coded_lines_each": coded,
            "raw_lines": int(retained) * skip, "work_lines": WORK_LINES,
            "bytes": LINE * total, "repeat_source_visits": repeats,
            "first_tap_payload_bytes_direct": taps * width,
        }
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    trace = schedule(SIDE)
    result = {"trace": trace, "layouts": compare(trace)}
    args = parser.parse_args()
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(result)
