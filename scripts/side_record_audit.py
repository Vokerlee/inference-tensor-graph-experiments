"""Audit the finite side-record bound and its native integer implementations."""

from collections import Counter
import json
from pathlib import Path
from random import Random

from side_record import TRIPLES, Projection, digits, pack, streaming_digits, unpack
from side_record_converse import audit_small_images, bf16_profiles


def checked_profiles(width):
    reference = bf16_profiles(width)
    for word, f in reference.items():
        assert digits(word, width) == f
    return reference


def verify_codewords(profiles, program, masks):
    used = set()
    max_lane = max_repair = 0
    for f in profiles:
        for mask in masks:
            products, code = program.prepare(f, mask)
            used.add(code)
            residual = program.corrections(mask, code)
            forecast = program.combine(products)
            assert all(f[t] == forecast[t] + residual[t] for t in range(8))
            assert all(residual[t] == 0 for t in range(8) if t not in mask)
            max_lane = max(max_lane, *map(abs, products))
            max_repair = max(max_repair, *map(abs, residual))
    assert max(max_lane, max_repair) <= 127
    return dict(states=len(used), max_operand=max_lane, max_correction=max_repair)


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def exercise_panel(profiles, name):
    """Issue early products before selecting the reply. Visit only the allowed records."""
    rng = Random(20261227)
    ready, late, outputs = 112, 208, 128
    separate = name == "separate"
    programs, masks = [], []
    for j in range(ready):
        mask = TRIPLES[j // 14]
        if name == "wide":
            mask = TRIPLES[j // 56]
        masks.append(mask)
        programs.append(Projection(mask) if separate else Projection(subtract_six=name == "tight"))
    coverage = Counter(i for mask in masks for i in mask)
    assert max(coverage.values()) == (56 if name == "wide" else 42)

    weights = [
        [int(o == j) if separate else (-1) ** (o & j).bit_count() for j in range(ready)]
        for o in range(outputs)
    ]
    incoming = [[rng.randrange(-128, 128) for _ in range(late)] for _ in range(outputs)]
    changed = entries = 0

    for start in range(0, len(profiles), ready):
        early = [profiles[(start + j) % len(profiles)] for j in range(ready)]
        prepared = [programs[j].prepare(early[j], masks[j]) for j in range(ready)]
        codes = [item[1] for item in prepared]
        issue_rows = list(zip(*(item[0] for item in prepared)))
        assert len(issue_rows) == 5
        predicted = []
        for o, w in enumerate(weights):
            partials = [dot(x, w) for x in issue_rows]
            decoder = programs[o] if separate and o < ready else programs[0]
            predicted.append(decoder.combine(partials))

        for t in range(8):
            fresh = [rng.randrange(-127, 128) for _ in range(late)]
            selected = [j for j, mask in enumerate(masks) if t in mask]
            corrections = [
                programs[j].corrections(masks[j], codes[j])[t] for j in selected
            ]
            if name != "wide":
                assert len(selected) + late <= 256
            direct = [f[t] for f in early] + fresh
            for o, w in enumerate(weights):
                expected = dot(direct, w + incoming[o])
                delayed = dot(fresh, incoming[o])
                correction = dot(corrections, [w[j] for j in selected])
                result = predicted[o][t] + correction + delayed
                assert result == expected
                entries += 1
                changed += predicted[o][t] + delayed != expected

    assert changed > 0
    return dict(
        entries=entries, mismatches=0, changed_without_correction=changed,
        old_lanes_per_reply=[coverage[t] for t in range(8)],
        peak_late_issues=(max(coverage.values()) + late + 255) // 256,
    )


def audit_stream():
    words = checked_profiles(4)
    profiles = set(words.values())
    extremes = []
    signs = set()
    for group in range(1, 4):
        maximum = [0, 0]
        for f in profiles:
            (fine, a, b), delta = streaming_digits(f, group)
            signs.add(delta)
            assert max(abs(fine), abs(a), abs(b)) <= 7
            maximum = [max(maximum[0], abs(a)), max(maximum[1], abs(b))]
            prediction = [fine, a + b, a, b]
            prediction[group] += delta if group == 1 else -delta
            assert tuple(prediction) == f
        extremes.append(maximum)
    assert signs == {-1, 0, 1}
    bounds = [32 * 128 * sum(x) for x in zip(*extremes)]
    for sign_a in (-1, 1):
        for sign_b in (-1, 1):
            values = (sign_a * bounds[0], sign_b * bounds[1])
            assert unpack(pack(*values)) == values
    return dict(words=len(words), profiles=len(profiles), side=sorted(signs), bounds=bounds)


def main():
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    words = checked_profiles(8)
    profiles = sorted(set(words.values()))
    small = audit_small_images(words)
    tight = verify_codewords(profiles, Projection(subtract_six=True), TRIPLES)
    wide = verify_codewords(profiles, Projection(), TRIPLES[:2])
    alternatives = [
        verify_codewords(profiles, Projection(mask), [mask]) for mask in TRIPLES
    ]
    assert tight["states"] == 21 and wide["states"] == 15
    assert max(a["states"] for a in alternatives) <= 15
    result = dict(
        grid_and_converse=small,
        dense_42=tight, dense_56=wide, separate_max=max(a["states"] for a in alternatives),
        panels={name: exercise_panel(profiles, name) for name in ("tight", "wide", "separate")},
        streaming_int4=audit_stream(),
    )
    Path("side-record.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
