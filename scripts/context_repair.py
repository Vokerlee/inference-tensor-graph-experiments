"""Replay both orders with pinned W8 projections and deterministic integer inputs."""

from argparse import ArgumentParser
from fractions import Fraction
from hashlib import sha256, shake_256
import json
from pathlib import Path
from struct import iter_unpack, pack, unpack

from check_context_expansion import projection, quantize
from global_context_source import read_span


FOLLOWING = "stages.0.1.conv1_1x1.conv.weight"
POSITIONS = 4096


def next_projection(local):
    size, = unpack("<Q", read_span(0, 8, local))
    header = read_span(8, size, local)
    layer = json.loads(header)[FOLLOWING]
    assert layer["shape"] == [64, 256, 1, 1] and layer["dtype"] == "F32"
    start, end = layer["data_offsets"]
    assert end - start == 64 * 256 * 4
    offset = 8 + size + start
    raw = read_span(offset, end - start, local)
    values = [Fraction(x) for x, in iter_unpack("<f", raw)]
    matrix = [quantize(values[i:i + 256]) for i in range(0, len(values), 256)]
    return matrix, {"key": FOLLOWING, "offset": offset, "length": len(raw),
                    "sha256": sha256(raw).hexdigest(),
                    "header_sha256": sha256(header).hexdigest()}


def codes(i, name, size):
    return shake_256(f"context/1/{name}/{i}".encode()).digest(size)


def update(tokens):
    mass = 0
    sums = [0] * 64
    for x in tokens:
        weight = 1 + x[0] * x[0]
        mass += weight
        for j, value in enumerate(x):
            sums[j] += weight * value
    return [value // mass - 128 for value in sums]


def project(matrix, x):
    return [sum(a * b for a, b in zip(row, x, strict=True)) for row in matrix]


def activate(accumulator, residual):
    return [max(0, min(255, s // 512 + skip)) for s, skip in zip(
        accumulator, residual, strict=True
    )]


def replay(local, receipt):
    raw, source = projection(local)
    assert source == receipt
    first = [quantize(row) for row in raw]
    second, next_source = next_projection(local)
    assert source["header_sha256"] == next_source["header_sha256"]
    tokens = [codes(i, "input", 64) for i in range(POSITIONS)]
    g = update(tokens)
    assert min(g) >= -128 and max(g) <= 127
    correction = project(first, g)

    output_hash = sha256()
    clipped_positions = changed_outputs = 0
    for i, x in enumerate(tokens):
        skip = codes(i, "skip", 256)
        shifted = [a + b for a, b in zip(x, g, strict=True)]
        direct = project(first, shifted)
        early = project(first, x)
        repaired = [a + b for a, b in zip(early, correction, strict=True)]
        assert direct == repaired
        reference = project(second, activate(direct, skip))
        halves = [activate(repaired[j:j + 128], skip[j:j + 128]) for j in (0, 128)]
        completed = project(second, halves[0] + halves[1])
        assert reference == completed
        output_hash.update(pack("<64i", *completed))

        # Inserting saturation changes the graph. The late addition is then unsafe.
        clamped = [max(0, min(255, a)) for a in shifted]
        if clamped != shifted:
            clipped_positions += 1
            other = project(second, activate(project(first, clamped), skip))
            changed_outputs += sum(a != b for a, b in zip(reference, other, strict=True))

    return {
        "first": source,
        "second": next_source,
        "positions": POSITIONS,
        "projection_entries_equal": POSITIONS * 256,
        "final_entries_equal": POSITIONS * 64,
        "final_int32_le_sha256": output_hash.hexdigest(),
        "signed_update": g,
        "saturation_control": {
            "positions_with_clipping": clipped_positions,
            "changed_final_entries": changed_outputs,
        },
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--certificate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    receipt = json.loads(args.certificate.read_text())["receipt"]
    result = replay(args.weights, receipt)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
