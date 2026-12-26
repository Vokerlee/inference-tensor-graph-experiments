"""Independent finite-alphabet checks of two BF16 records, without trained inputs."""

import argparse
import json
from collections import Counter
from itertools import product
from math import ceil, log2
from pathlib import Path
from struct import pack, unpack

from bf16_tap_record import Record, join, site_exponent, split, tap


def value(word):
    return unpack(">f", pack(">HH", word, 0))[0]


def check_alphabet():
    """The oracle uses exact binary64 scaling plus Python's even rounding."""
    max_word = 0x4100  # 8 in BF16
    checks = 0
    bounds = {}
    representatives = {}
    for exponent in range(-127, 2):
        scale = 2.0**exponent
        classes = Counter()
        for magnitude in range(max_word + 1):
            if value(magnitude) > 7 * scale:
                break
            for sign in (0, 0x8000):
                word = sign | magnitude
                exact = value(word) / scale
                label, offset = split(word, exponent)
                assert join(label, offset, exponent) == word
                profile = tuple(round(exact / (1 << t)) for t in range(4))
                assert tuple(tap(label, t) for t in range(4)) == profile
                assert tap(label, 4) == tap(label, 128) == 0
                bits = (15 if label is None else
                        7 if abs(profile[0]) <= 2 else
                        6 if abs(profile[0]) <= 4 else 5)
                assert 0 <= offset < 1 << bits
                if exponent == -2:
                    representatives[profile] = word
                classes[profile[:min(4, 2 - exponent)]] += 1
                checks += 1
        if exponent in {-127, -2, 0, 1}:
            bounds[str(exponent)] = dict(
                distinct=len(classes), total=sum(classes.values()),
                largest=max(classes.values()),
            )
    for magnitude in range(max_word + 1):
        peak = value(magnitude)
        exponent = max(-127, ceil(log2(peak / 7))) if peak else -127
        assert site_exponent([magnitude, 0x8000]) == exponent
    assert len(representatives) == 29
    assert bounds["-2"]["largest"] == 31746
    assert bounds["0"]["total"] > 1 << 15
    return checks, bounds, tuple(representatives.values())


def domains(record, representatives):
    """Cover every reserved header rank and every four-lane profile at E=-2."""
    for first in range(record.ends[-1]):
        labels, fragment, _ = record.unrank(first)
        assert record.rank(labels, fragment)[0] == first
    try:
        record.unrank(record.ends[-1])
    except ValueError:
        pass
    else:
        raise AssertionError("reserved range was accepted")
    groups = 0
    for words in product(representatives, repeat=4):
        first, second = record.encode(words, -2)
        assert first < 1 << record.first_bits
        assert 0 <= second < 1 << record.extra_bits
        assert record.decode(first, second, -2) == words
        groups += 1
    assert groups == 29**4
    return {"ranks": record.ends[-1], "products": groups}


def check_sites(record):
    cases = 0
    for exponent in range(-127, 2):
        scale = 2.0**exponent
        anchor = min(7 * scale, 8.0)
        anchor_word = unpack(">HH", pack(">f", anchor))[0]
        for salt in (0, 1, 13, 61):
            words = [anchor_word, 0, 0x8000, anchor_word | 0x8000]
            for i in range(60):
                # Include large zero payloads and endpoint-adjacent nonzeros.
                word = (anchor_word - salt - 17 * i) % (anchor_word + 1)
                words.append(word | (0x8000 if i % 2 else 0))
            assert site_exponent(words) == exponent
            first_stream, tail_stream = exponent + 127, 0
            for i in range(0, 64, 4):
                first, second = record.encode(words[i:i + 4], exponent)
                first_stream = (first_stream << record.first_bits) | first
                tail_stream = (tail_stream << record.extra_bits) | second
            for i in range(60, -1, -4):
                first_stream, first = divmod(first_stream, 1 << record.first_bits)
                tail_stream, second = divmod(tail_stream, 1 << record.extra_bits)
                group = tuple(words[i:i + 4])
                assert record.decode(first, second, exponent) == group
                for t in range(min(5, 2 - exponent)):
                    reference = tuple(round(value(w) / (scale * (1 << t))) for w in group)
                    assert record.digits(first, t) == reference
            assert first_stream == exponent + 127 and tail_stream == 0
            cases += 1
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checks, bounds, words = check_alphabet()
    result = {"scalar_exponent_pairs": checks, "domains": bounds}
    for h, s in ((20, 42), (21, 40)):
        record = Record(h, s)
        report = domains(record, words)
        report["sites"] = check_sites(record)
        result[f"{h}+{s}"] = report
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
