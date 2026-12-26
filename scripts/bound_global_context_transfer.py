"""Post-prediction transfer bounds for all module inputs in [0,2]."""

import argparse
import json
from fractions import Fraction as F
from pathlib import Path

from check_global_context_cut import ONE, ceil_div, output_function
from global_context_source import load


def norm_inf(rows):
    return max(sum(map(abs, row)) for row in rows)


def transfer_bound(p):
    """Common scale for local centered features and log mean exponential mass."""
    reduce = p["mlp_add.fc1.weight"]
    means = [sum(col) / 8 for col in zip(*reduce)]
    centered = [[w - m for w, m in zip(row, means)] for row in reduce]
    radius = norm_inf(centered)
    scale = max(F(1), radius, norm_inf(p["conv_attn.weight"]))
    power = max(0, (ceil_div(scale.numerator, scale.denominator) - 1).bit_length())
    back = norm_inf(p["mlp_add.fc2.weight"])
    gain = max(map(abs, p["mlp_add.norm.weight"]))
    # sqrt(8) < 3 and the normalization floor is 1/1000.
    k = (1 << power) * (14 + radius / 2) * 3000 * back * gain
    return power, ceil_div(k.numerator, k.denominator)


def obstruction(p):
    """Minimum over all frozen crossings of the largest local output difference."""
    outputs = output_function(p)
    anchor = list(outputs(0, rounded=False))
    margin = None
    worst = None
    for distance in range(512, 4097, 2):
        crossed = outputs(distance, rounded=False)
        lower = max(max(0, x.lo - y.hi, y.lo - x.hi)
                    for x, y in zip(anchor, crossed, strict=True))
        if margin is None or lower < margin:
            margin, worst = lower, distance
    return worst, margin * 10**9 // (2 * ONE)


def compare(p):
    power, k = transfer_bound(p)
    worst, half_gap = obstruction(p)
    min_width = (k * 10**9 // half_gap).bit_length() if half_gap else None
    return {
        "scale_power": power,
        "error_factor_rounded_up": k,
        "worst_distance": worst,
        "half_gap_billionths_rounded_down": half_gap,
        "first_width_with_overlap": min_width,
        "lines_per_batch16": {
            str(w): ceil_div(16 * 8 * w, 2048) + ceil_div(16 * 7 * w, 2048)
            for w in (16, 24, 32, 48, 64, 112, 113)
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--certificate", type=Path, required=True)
    parser.add_argument("--local", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    params, receipt = load(args.local)
    assert receipt == json.loads(args.certificate.read_text())["source"]
    result = compare(params)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(result)
