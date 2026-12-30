"""Price the changed ends of a paired-strip dense integer graph.

Prediction: at 256 values/tick, acquisition, peak selection, conversion,
tag alignment and signed conditioning fit below 163840 ticks. A serialized
128-value converter without forwarding cannot. Reject on any mismatched
field, overwritten state, timing violation or missed deadline. The source
is a deterministic adversarial tag pattern. This is not a quality test.
"""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from strip_circuits import POINTS, decode, negated_numerators, panels, transform
from strip_service import CHANNELS, ISSUES, MIB, OUTPUT, PAIRS, START, WEIGHTS

PARENT = Path("reports/statistics/2026-12-30-strip-service/strip-service.json")
DIGEST = "8280290508ab35c62f309b12f3fb5db5ca813c07d87cee20e82718e7c161ed59"
SIDE = 256
WIDTH = SIDE + 2
SCALES = (1, 2, 4, 8)
TAPS = ((7, 0, -3), (2, -4, 6), (0, 3, 5))
CONVERT = 36
READY = CONVERT + 2
READOUT = READY + OUTPUT
STORE = READOUT + 2
TAG_DEPTH = 512


def nearest(value, divisor):
    quotient, remainder = divmod(value, divisor)
    up = 2 * remainder > divisor or (2 * remainder == divisor and quotient % 2)
    return quotient + int(up)


def quantize(value, scale):
    return min(6, max(-6, nearest(value, scale)))


def condition(value, scale, bias):
    return min(127, max(-128, nearest(value * scale + bias, 128)))


def check_observations():
    for scale in SCALES:
        for x in range(-48, 49):
            assert quantize(x, scale) == min(6, max(-6, round(x / scale)))
    cuts = {}
    for scale in SCALES[1:]:
        assert 7 * (scale // 2) < 6 * scale <= 7 * scale
        cuts[scale] = [x for x in range(-6, 6)
                       if quantize(x, scale) != quantize(x + 1, scale)]
    assert not set(cuts[4]).intersection(cuts[8])
    assert 2 in set(cuts[2]).intersection(cuts[4])
    for scale in SCALES:
        for y in range(-6, 7):
            high, low = 64 - y * scale, -64 - y * scale
            assert -128 <= low < high <= 127
            assert condition(y, scale, high) == condition(y, scale, low) == 0
            assert condition(y + 1, scale, high) > 0
            assert condition(y - 1, scale, low) < 0
            assert condition(y, scale, 0) == 0
    return dict(cuts=cuts, ties=2 * 4 * 13, raw_levels=97)


def sample(row, col):
    # All channels are identical for the numerical test. Each strip has
    # a scale marker on a horizontally private column and shared neighbors.
    if col % 4 == 2:
        value = 6 * SCALES[(col // 4) % 4]
    else:
        value = 1 + (row * 3 + col * 5) % 6
    return value if (row + col) % 2 else -value


def aligned_word(address):
    row, col = divmod(2 * address, WIDTH)
    assert row < WIDTH and col % 2 == 0 and col + 1 < WIDTH
    return sample(row, col), sample(row, col + 1)


def issue_values(pair):
    strips = [list(zip(*map(transform, strip))) for strip in pair]
    sums = []
    for p, left, right in zip(POINTS, *strips):
        coeffs = [c if p is None else a + p * (b + p * c) for a, b, c in TAPS]
        sums.append([CHANNELS * sum(x * w for x, w in row)
                     for row in panels(left, right, coeffs)])
    return [[decode(x) for x in negated_numerators((v[i], v[2]) for v in sums)]
            for i in range(2)]


def acquire(index):
    row, start = divmod(index, SIDE // 8)
    for side in range(2):
        peak_flags = [False] * 3
        codes = []
        addresses = []
        for dy in range(3):
            values = []
            for part in range(3):
                addr = (row + dy) * (WIDTH // 2) + 4 * start + 2 * side + part
                addresses.append(addr)
                word = aligned_word(addr)
                values.extend(word)
                for k, limit in enumerate((7, 14, 28)):
                    peak_flags[k] |= any(abs(x) > limit for x in word)
            codes.append(values)
        scale = SCALES[sum(peak_flags)]
        yield addresses, scale, [[quantize(x, scale) for x in line] for line in codes]


def check_direct(index, decoded, tag, written):
    y, group = divmod(index, SIDE // 8)
    for side in range(2):
        left = group * 8 + side * 4
        raw = [[sample(y + dy, left + dx) for dx in range(6)] for dy in range(3)]
        peak = max(abs(x) for row in raw for x in row)
        scale = next(g for g in SCALES if peak <= 7 * g)
        assert scale == tag[side]
        for j in range(4):
            expected = CHANNELS * sum(
                max(-6, min(6, round(raw[dy][j + dx] / scale))) * TAPS[dy][dx]
                for dy in range(3) for dx in range(3))
            word = decoded[side][j]
            assert word == expected
            for bias in (-128, 37, 127):
                reference = max(-128, min(127, round((expected * scale + bias) / 128)))
                assert condition(word, tag[side], bias) == reference
            address = y * SIDE + left + j
            assert address not in written
            written.add(address)


def schedule():
    assert SIDE ** 2 == PAIRS * 8 and ISSUES == 18 and CHANNELS == 128
    addresses = Counter()
    tags = Counter()
    written = set()
    ring = [None] * TAG_DEPTH
    last = [-1] * 3
    queue = {}
    high_water = 0
    end = 0
    for tick in range(PAIRS * ISSUES + STORE):
        index, offset = divmod(tick, ISSUES)
        if offset == 0 and index < PAIRS:
            assert last[index % 3] < tick
            rows = list(acquire(index))
            reads = [addr for stripe, _, _ in rows for addr in stripe]
            assert len(reads) == ISSUES
            addresses.update(reads)
            # One compare, eight binary OR stages, a running OR and
            # one priority encoder. The last of 18 words starts at 17.
            encode = tick + 17 + 1 + 8 + 1 + 1
            assert encode <= tick + CONVERT
            for j in range(ISSUES):
                other = (tick + CONVERT + j) // ISSUES
                assert other % 3 != index % 3
            last[index % 3] = tick + CONVERT + ISSUES - 1
            tag = tuple(scale for _, scale, _ in rows)
            tags.update(tag)
            assert tag[0] != tag[1]
            queue[encode] = ("write", index, tag)
            queue[tick + READOUT - 1] = ("read", index, issue_values([r[2] for r in rows]))
        if tick not in queue:
            continue
        op, index, payload = queue.pop(tick)
        slot = index % TAG_DEPTH
        if op == "write":
            assert ring[slot] is None
            ring[slot] = (index, payload)
            high_water = max(high_water, sum(x is not None for x in ring))
        else:
            owner, tag = ring[slot]
            assert owner == index
            ring[slot] = None
            check_direct(index, payload, tag, written)
            assert tick + 1 + 2 >= end
            end = tick + 1 + 2 + 8
    assert (READOUT - 1) % ISSUES != encode % ISSUES
    assert not queue and not any(ring) and len(written) == SIDE ** 2
    assert sum(addresses.values()) == PAIRS * ISSUES
    assert len(addresses) == WIDTH * WIDTH // 2
    assert high_water < TAG_DEPTH
    threshold = 20 * PAIRS
    finish = START + end
    assert finish == START + (PAIRS - 1) * ISSUES + STORE + 8
    assert finish < threshold < PAIRS * 36
    return dict(raw_words=sum(addresses.values()), unique_words=len(addresses),
                stores=len(written), scale_histogram=dict(tags), max_tags=high_water,
                first_output=START + STORE, ticks=finish, deadline=threshold,
                margin=threshold - finish, serial_converter_ticks=36 * PAIRS)


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    payload = PARENT.read_bytes()
    assert sha256(payload).hexdigest() == DIGEST
    base = json.loads(payload)
    assert START == base["delivery"]["start"]
    assert OUTPUT == base["delivery"]["first_output"] - START
    # Keep every previous allowance, including the ring reserve.
    args = base["memory"]["arguments"]["bytes"] + 3 * 18 * 256 + 8192
    result = base["memory"]["results"]["bytes"] + TAG_DEPTH + 8192
    common = WEIGHTS + CHANNELS * (1 + WIDTH ** 2 + SIDE ** 2)
    assert max(args, result) <= 2 * MIB and common <= 64 * MIB
    data = dict(parent_sha256=DIGEST, observations=check_observations(),
                memory=dict(arguments=args, results=result, common=common),
                delivery=schedule())
    Path("conditioned-image.json").write_text(json.dumps(data, indent=2) + "\n")
    print(data["delivery"])


if __name__ == "__main__":
    main()
