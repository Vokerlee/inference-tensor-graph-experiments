"""Test one fixed library of admissible masks on the archived W8 projections."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from struct import pack

from check_context_expansion import PRIME, minor, projection, quantize
from context_repair import POSITIONS, activate, codes, next_projection, project


def library():
    rows = [tuple((i & j).bit_count() % 2 for i in range(64)) for j in range(1, 64)]
    rows.append(tuple(1 - x for x in rows[0]))
    return rows


def certify(weights, patterns):
    joined = [a + b for a, b in zip(weights[:128], weights[128:], strict=True)]
    witness = minor(joined)
    mass = {sum(row) for row in patterns}
    distance = min(sum(x != y for x, y in zip(a, b, strict=True))
                   for i, a in enumerate(patterns) for b in patterns[:i])
    passed = witness["certified"] and mass == {32} and distance == 32
    # In one panel rank equals Hamming distance. Across panels it equals
    # the union size because the two sets of columns are jointly independent.
    rank_floor = min(distance, min(mass)) if passed else None
    packets = 2 * (POSITIONS // 2)
    pairs = packets * (packets - 1) // 2
    numerator = pairs * (2**33)**2
    return {
        "prime": PRIME,
        "concatenation": witness,
        "mask_sizes": sorted(mass),
        "minimum_distance": distance,
        "rank_floor": rank_floor,
        "union_numerator": numerator,
        "union_denominator": 8**rank_floor if passed else None,
        "prediction_confirmed": passed and numerator < 8**rank_floor,
    }


def compare(first, second, patterns):
    g = [-1 - b % 8 for b in codes(0, "external", 64)]
    projected = [project(first, [u * z for u, z in zip(mask, g, strict=True)])
                 for mask in patterns]
    single = project(first, g)
    digest = sha256()
    changed = 0

    for i in range(POSITIONS):
        label = (i // 32) % 64
        mask = patterns[label]
        x = [live * (8 + b % 248) for live, b in zip(
            mask, codes(i, "gated", 64), strict=True
        )]
        skip = codes(i, "skip", 256)
        raw = project(first, x)
        direct = project(first, [min(255, max(0, z + t)) for z, t in zip(x, g, strict=True)])
        corrected = [a + b for a, b in zip(raw, projected[label], strict=True)]
        assert corrected == direct
        result = project(second, activate(direct, skip))
        replay = []
        for j in (0, 128):
            replay.extend(activate(corrected[j:j + 128], skip[j:j + 128]))
        assert project(second, replay) == result
        digest.update(pack("<64i", *result))
        wrong = [a + b for a, b in zip(raw, single, strict=True)]
        control = project(second, activate(wrong, skip))
        changed += sum(a != b for a, b in zip(result, control, strict=True))
    return {
        "positions": POSITIONS,
        "external_shift": g,
        "distinct_corrections": len({tuple(row) for row in projected}),
        "accumulator_matches": POSITIONS * 256,
        "second_projection_matches": POSITIONS * 64,
        "changed_final_entries_single_bias": changed,
        "final_int32_le_sha256": digest.hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--certificate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw, receipt = projection(args.weights)
    assert receipt == json.loads(args.certificate.read_text())["receipt"]
    first = [quantize(row) for row in raw]
    second, other = next_projection(args.weights)
    assert other["header_sha256"] == receipt["header_sha256"]
    patterns = library()
    result = {
        "first": receipt,
        "second": other,
        "ranks": certify(first, patterns),
        "replay": compare(first, second, patterns),
    }
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
