"""Audit emitted products symbolically and screen archived causal geometries."""

from collections import Counter
import gzip
import json
from hashlib import sha256
from math import ceil, lcm
from pathlib import Path

from temporal_issues import early_terms, late_terms, movable, ordinary

CAPTURE = Path("reports/statistics/2026-12-01-wan-temporal-controls/"
               "wan-real-video-capture-20261201/report.json.gz")


def check_identity(channels, reply, products):
    # Independent target: output j uses source plane j + tap at that same channel.
    residual = Counter()
    for output in (0, 1):
        for i in range(channels):
            for tap in range(3):
                residual[output, tap, i, reply, output + tap, i] = -1
    for direction, weights, operands in products:
        for output, factor in enumerate(direction):
            if factor:
                for (tap, i), w in weights.items():
                    for (choice, plane, j), x in operands.items():
                        residual[output, tap, i, choice, plane, j] += factor * w * x
    return sum(bool(coefficient) for coefficient in residual.values())


def check_stage(terms, width, count):
    usage = Counter(direction for direction, _, _ in terms)
    assert len(usage) == count and max(usage.values()) <= width
    return sorted(usage.values())


def bit_cost(terms):
    # One common output division per direction. No port-specific optimization.
    costs = []
    for key in sorted({direction for direction, _, _ in terms}):
        rows = [(w, a) for direction, w, a in terms if direction == key]
        divisor = lcm(*(x.denominator for _, a in rows for x in a.values()))
        weight = max(127 * sum(map(abs, w.values())) for w, _ in rows)
        activation = max(int(divisor * 7 * sum(map(abs, a.values()))) for _, a in rows)
        costs.append((activation.bit_length() + 1, weight.bit_length() + 1, divisor))
    return [max(column) for column in zip(*costs)]


def check_case(channels, width, choices, corrupt=False):
    count = max(ceil(4 * channels / width), 1 + ceil(3 * channels / width))
    baseline = list(ordinary(channels, width))
    check_stage(baseline, width, count)
    assert not check_identity(channels, 0, baseline)
    if not movable(channels, width, choices):
        return None

    common, assignment = early_terms(channels, width, choices)
    check_stage(common, width, 1)
    assert all(plane < 2 for _, _, a in common for _, plane, _ in a)
    native = None
    if count == 3:
        split, same_assignment = early_terms(channels, width, choices, native=True)
        assert assignment == same_assignment
        check_stage(split, width, 1)
        native = bit_cost(split)
    cost = bit_cost(common)
    for reply in range(choices):
        late = list(late_terms(channels, width, reply, assignment))
        check_stage(late, width, count - 1)
        assert not check_identity(channels, reply, common + late)
        cost = list(map(max, cost, bit_cost(late)))
        if native:
            assert not check_identity(channels, reply, split + late)
            native = list(map(max, native, bit_cost(late)))
            assert native == [5, 8, 1]
        if corrupt:
            direction, w, x = common[0]
            inverted = [(direction, w, {key: -value for key, value in x.items()})]
            assert check_identity(channels, reply, inverted + common[1:] + late)
            if choices > 1:
                dropped = [(d, w, {k: v for k, v in a.items() if k[0] == reply})
                           for d, w, a in late]
                assert check_identity(channels, reply, common + dropped)
    return dict(issues=count, early_products=len(common), port_bounds=cost, native_split=native)


def small_programs():
    totals = Counter()
    for channels in range(1, 11):
        for width in range(1, 3 * channels + 2):
            for q in range(1, 5):
                result = check_case(channels, width, q)
                totals["ordinary"] += 1
                if result:
                    totals[f"moves_{result['issues']}"] += 1
                    totals["replies"] += q
    return totals


def boundaries():
    # Also include a four-issue case with two answers and a one-channel change.
    out = []
    for width in (128, 256):
        for channels in (3 * width // 8, width // 2, 3 * width // 4,
                         8 * width // 11, 8 * width // 11 + 1):
            for q in range(1, 5):
                result = check_case(channels, width, q, corrupt=True)
                out.append(dict(K=width, C=channels, replies=q, program=result))
    return out


def capture():
    calls = json.loads(gzip.decompress(CAPTURE.read_bytes()))["calls"]
    shapes, coverage = Counter(), Counter()
    eligible = Counter()
    for row in calls:
        cin = row["input_shape"][1]
        kernel = "x".join(map(str, row["kernel"]))
        cached = row["cache_shape"][2] if row["cache_shape"] else 0
        pairs = row["output_shape"][2] // 2
        shapes[kernel, cin, cached, pairs] += 1
        coverage["calls"] += 1
        if not row["temporal_candidate"]:
            continue
        coverage["dense_temporal"] += 1
        coverage["output_planes"] += row["output_shape"][2]
        coverage["paired_calls"] += pairs > 0
        if not pairs or cached != 2 or row["input_shape"][2] < 2:
            continue
        coverage["two_cache_and_pair"] += 1
        # The first adjacent output pair is the one fed by the two cached planes.
        for axes, factor in enumerate((9, 3, 1)):
            for width in (128, 256):
                for q in (1, 2, 4):
                    if movable(factor * cin, width, q):
                        eligible[axes, width, q] += 1
    return dict(sha256=sha256(CAPTURE.read_bytes()).hexdigest(), coverage=coverage,
                kernel_cin_cache_pairs_calls=[[*k, v] for k, v in sorted(shapes.items())],
                eligible_axes_width_q_calls=[[*k, v] for k, v in sorted(eligible.items())])


def main():
    report = {"small_grid": small_programs(), "boundaries": boundaries(), "wan": capture()}
    Path("temporal-issue.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
