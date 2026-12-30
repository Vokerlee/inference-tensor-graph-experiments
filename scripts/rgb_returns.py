"""Exact response counts at the trained SDXL RGB convolution interface."""

from __future__ import annotations

import argparse
import json
import struct
import time
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
from math import gcd
from pathlib import Path
from typing import Iterable
from urllib.error import URLError
from urllib.request import Request, urlopen

REVISION = "462165984030d82259a11f4367a4eed129e94a7b"
URL = (
    "https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/resolve/"
    + REVISION + "/vae/diffusion_pytorch_model.safetensors"
)
HEADER_HASH = "11ff3c6dc0d07ceb8afd2659efeaba544fcdc4fcb07dcf0ad48642d1b159dba4"
KERNEL_HASH = "6a899308aebdd1384a03f52c24e30b9692780198373b1e3834042a53f1996da3"
PARAMETER = "decoder.conv_out.weight"
AXES = 3
SIZE = 96
GROUPS = 12
RADIX = 12
DEPTH = 4
PEAK = RADIX**DEPTH
BUDGET = 3 * 6 * 256
Vector = tuple[int, int, int]


def read_range(start: int, length: int, local: Path | None) -> bytes:
    if length <= 0 or length > 32768 or start < 0:
        raise ValueError("outside the two requested ranges")
    if local is not None:
        with local.open("rb") as stream:
            stream.seek(start)
            data = stream.read(length)
    else:
        span = f"{start}-{start + length - 1}"
        request = Request(URL, headers={"Range": f"bytes={span}", "Accept-Encoding": "identity"})
        for attempt in range(3):
            try:
                with urlopen(request, timeout=45) as response:
                    if response.status != 206 or not response.headers.get(
                        "Content-Range", ""
                    ).startswith(f"bytes {span}/"):
                        raise ValueError("refusing a full or unrelated response")
                    data = response.read(length + 1)
                break
            except (TimeoutError, URLError):
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
    if len(data) != length:
        raise ValueError("truncated range")
    return data


def load_columns(local: Path | None) -> list[Vector]:
    raw = read_range(0, 27816, local)
    assert int.from_bytes(raw[:8], "little") == len(raw) - 8
    assert sha256(raw[8:]).hexdigest() == HEADER_HASH
    info = json.loads(raw[8:])[PARAMETER]
    assert info["shape"] == [3, 128, 3, 3] and info["dtype"] == "F32"
    start, stop = info["data_offsets"]
    kernel = read_range(len(raw) + start, stop - start, local)
    assert len(kernel) == 13824 and sha256(kernel).hexdigest() == KERNEL_HASH
    values = [Fraction(x) for x, in struct.iter_unpack("<f", kernel)]
    rows = []
    width = GROUPS * SIZE
    for start in range(0, len(values), width):
        row = values[start:start + width]
        unit = max(map(abs, row)) / 7
        rows.append([round(x / unit) for x in row])
    return list(zip(*rows, strict=True))


def cross(a: Vector, b: Vector) -> Vector:
    x, y, z = a
    u, v, w = b
    return y * w - z * v, z * u - x * w, x * v - y * u


def dot(a: Vector, b: Vector) -> int:
    return sum(x * y for x, y in zip(a, b, strict=True))


def ray(v: Vector) -> Vector:
    factor = gcd(*v)
    if not factor:
        raise ValueError("null direction")
    if next(x for x in v if x) < 0:
        factor = -factor
    return tuple(x // factor for x in v)


def elementary(weights: Iterable[int]) -> list[int]:
    """Distinct directions, with the original occurrence counts."""
    e = [1, 0, 0, 0]
    for weight in weights:
        for i in range(3, 0, -1):
            e[i] += weight * e[i - 1]
    return e


def count_columns(columns: list[Vector]) -> dict:
    rays = Counter(ray(v) for v in columns if any(v))
    # A pair of different rays determines one plane. All triples of
    # distinct rays in that plane must be subtracted exactly once.
    planes = defaultdict(set)
    for a, b in combinations(rays, 2):
        planes[ray(cross(a, b))].update((a, b))
    totals = elementary(rays.values())
    for members in planes.values():
        totals[3] -= elementary(rays[v] for v in members)[3]

    # Independent route: fix a pivot and count independent pairs in the
    # quotient. Every independent triple has exactly three pivot choices.
    pivot_total = pair_total = 0
    for a, weight in rays.items():
        quotient = Counter()
        for b, count in rays.items():
            if b != a:
                quotient[ray(cross(a, b))] += count
        pair_total += weight * sum(quotient.values())
        pivot_total += weight * elementary(quotient.values())[2]
    assert pair_total == 2 * totals[2] and pivot_total == 3 * totals[3]
    assert totals[1] == sum(any(v) for v in columns)
    return {
        "columns": len(columns),
        "directions": len(rays),
        "independent_sets": totals,
        "weighted_count": sum(count * 11**size for size, count in enumerate(totals)),
        "triple_pivot_sum": pivot_total,
    }


def select(groups: list[list[Vector]]) -> list[dict]:
    selected = []
    for group, cols in enumerate(groups):
        if selected and selected[-1]["group"] // 2 == group // 2:
            continue
        for i, j, k in combinations(range(SIZE - 1), 3):
            det = dot(cross(cols[i], cols[j]), cols[k])
            if gcd(det, RADIX) == 1:
                selected.append({
                    "group": group,
                    "free_indices": [i, j, k],
                    "columns": [cols[i], cols[j], cols[k]],
                    "determinant": det,
                    "peak": PEAK - RADIX**len(selected),
                })
                break
        if len(selected) == DEPTH:
            break
    return selected

# (activation multiplier, high weight multiplier, low weight multiplier)
FACTORS = {
    PEAK: (12, 12, 0),
    PEAK - 1: (13, 11, 11),
    PEAK - 12: (12, 12, -1),
    PEAK - 144: (13, 11, 0),
    PEAK - 1728: (12, 11, 0),
}


def controls(groups: list[list[Vector]], peaks: list[int]) -> dict:
    errors = [0] * AXES
    envelopes = [0] * AXES
    checked = 0
    for peak, cols in zip(peaks, groups, strict=True):
        approx = round(Fraction(peak, 144)) * 144
        assert approx in FACTORS and FACTORS[approx][2] == 0
        # The exact high and low dots share their input. The approximate
        # control has its own embedding using the rounded peak.
        for value in (peak, approx, PEAK):
            a, h, l = FACTORS[value]
            assert a * (144 * h + l) == value
            for weight in range(-7, 8):
                assert -128 <= weight * h <= 127 and -128 <= weight * l <= 127
                for k in range(12):
                    x = a * k - 64
                    assert -128 <= x <= 127
                    combined = (144 * (x * weight * h) + x * weight * l)
                    offset = weight * (144 * h + l) * (128 - 11 * a)
                    assert 2 * combined + offset == weight * value * (2 * k - 11)
                    checked += 1
        for k in range(12):
            source = round(Fraction(peak * (2 * k - 11), 12))
            assert abs(source) <= peak
            assert abs(12 * source - peak * (2 * k - 11)) < peak
        for column in cols:
            for i, weight in enumerate(column):
                errors[i] += abs(weight) * abs(peak - approx)
                envelopes[i] += abs(weight) * peak
    assert len(peaks) == GROUPS
    assert all(max(peaks[i:i + 2]) == PEAK for i in range(0, GROUPS, 2))
    return {
        "exact_results": 6,
        "embedding_factors": {str(p): FACTORS[p] for p in sorted(set(peaks))},
        "checked_term_identities": checked,
        "raw_dot_absolute_bound": GROUPS * SIZE * 128**2,
        "combined_numerator_absolute_bound": GROUPS * SIZE * 7 * 11 * PEAK,
        "common_peak_results": 3,
        "rounded_results": 3,
        "rounded_error_at_most": [str(Fraction(11 * x, 12)) for x in errors],
        "rounded_fraction_of_envelope": [
            str(Fraction(x, y)) for x, y in zip(errors, envelopes, strict=True)
        ],
    }


def evaluate(columns: list[Vector]) -> dict:
    groups = [columns[i:i + SIZE] for i in range(0, len(columns), SIZE)]
    chosen = select(groups)
    result = {
        "source": {"url": URL, "name": PARAMETER, "sha256": KERNEL_HASH},
        "quantized_sha256": sha256(bytes(x + 7 for v in columns for x in v)).hexdigest(),
        "prediction_confirmed": False,
        "witnesses": chosen,
    }
    if len(chosen) < DEPTH:
        result["failure"] = "missing modular witnesses in four distinct packets"
        return result

    special = {item["group"]: item["peak"] for item in chosen}
    peaks = [special.get(i, PEAK) for i in range(GROUPS)]
    free = [v for i, group in enumerate(groups) if i not in special for v in group[:-1]]
    evidence = count_columns(free)
    joint = PEAK**AXES * evidence["weighted_count"]
    capacity = (1 + 32640 * (BUDGET // AXES))**AXES
    extra_bits = ((joint - 1) // capacity).bit_length()
    tolerance_units = 0
    while joint > (tolerance_units + 1)**AXES * capacity:
        tolerance_units += 1

    result.update({
        "group_peaks": peaks,
        "other_groups": evidence,
        "answer_lower": joint,
        "three_result_capacity": capacity,
        "product_limit": BUDGET,
        "extra_bits_at_least": extra_bits,
        "impossible_below_absolute_error": str(Fraction(tolerance_units, 12)),
        "prediction_confirmed": joint > capacity,
        "controls": controls(groups, peaks),
    })
    if joint <= capacity:
        result["failure"] = "answer count did not exclude three integer results"
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, help="existing pinned safetensors input")
    parser.add_argument("--output", type=Path, default=Path("rgb-returns.json"))
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    result = evaluate(load_columns(args.weights))
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print("prediction confirmed:", result["prediction_confirmed"])


if __name__ == "__main__":
    main()
