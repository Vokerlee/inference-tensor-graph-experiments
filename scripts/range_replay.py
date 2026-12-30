"""Bit-exact stream handler for a signed projection after L1 normalization."""

import json
from dataclasses import dataclass, field
from math import comb
from pathlib import Path
from random import Random

N = 1 << 16
GROUPS = 64
LEVELS = 64
CAP = N // 2
WORD_BITS = 16
PAGE = 2048
SPARES = 12
SCRATCH = (GROUPS + SPARES) * PAGE
LIMIT = 5120
FIXED_TICKS = 384


@dataclass
class Band:
    count: int = 0
    total: int = 0
    fragment: int = 0
    extension: int = 0


@dataclass
class Handler:
    bands: list[Band] = field(default_factory=lambda: [Band() for _ in range(GROUPS)])
    heavy: int | None = None
    extra: list[int] = field(default_factory=lambda: [0] * LEVELS)
    previous: list[int] = field(default_factory=list)
    # The dictionary is the external word memory and the address audit.
    words: dict[int, int] = field(default_factory=dict)
    total: int = 0
    signed: int = 0
    reads: int = 0
    peak_decode: int = 0
    crossing: int | None = None

    @staticmethod
    def address(label: int, extension: int, offset: int) -> int:
        page = GROUPS + extension - 1 if extension else label
        address = page * PAGE + offset
        assert 0 <= address < SCRATCH
        return address

    def append(self, value: int, sign: int) -> None:
        assert 0 <= value < 4096 and sign in (-1, 1)
        self.total += value
        self.signed += sign * value
        assert self.total < 1 << 28 and -(1 << 27) <= self.signed < 1 << 27
        label, low = divmod(value, LEVELS)
        band = self.bands[label]
        if band.count == CAP:
            assert self.heavy in (None, label)
            self.heavy = label
            self.extra[low] += 1
            assert self.extra[low] < 1 << 16
            return

        index, bits = divmod(band.count * 6, WORD_BITS)
        packed = band.fragment | (low << bits)
        if bits + 6 >= WORD_BITS:
            offset = index % PAGE
            if index and not offset:
                self.previous.append(band.extension)
                assert len(self.previous) <= SPARES
                band.extension = len(self.previous)
            address = self.address(label, band.extension, offset)
            assert address not in self.words
            self.words[address] = packed & 65535
            packed >>= WORD_BITS

        band.fragment = packed
        band.total += low
        band.count += 1
        assert band.fragment < 1 << (6 * band.count % WORD_BITS)
        assert band.count < 1 << 16 and band.total < 1 << 21

    def replay(self, label: int) -> int:
        """Reverse the written pages, combining the saved high fragment first."""
        band = self.bands[label]
        count, bits = divmod(band.count * 6, WORD_BITS)
        extension = band.extension
        packed = band.fragment
        deviation = 0
        decoded = 0
        for index in range(count, -1, -1):
            if index < count:
                offset = index % PAGE
                address = self.address(label, extension, offset)
                packed = (packed << WORD_BITS) | self.words[address]
                bits += WORD_BITS
                self.reads += 1
                if extension and not offset:
                    extension = self.previous[extension - 1]
            self.peak_decode = max(self.peak_decode, bits // 6)
            while bits >= 6:
                bits -= 6
                low = packed >> bits
                packed &= (1 << bits) - 1
                assert low < LEVELS
                value = label * LEVELS + low
                deviation += abs(N * value - self.total)
                decoded += 1
        assert not bits and not packed and not extension
        assert decoded == band.count and self.reads == count
        return deviation

    def finish(self, screen: bool) -> tuple[bool, str]:
        exact = 0
        lower = upper_scaled = 0
        for label, band in enumerate(self.bands):
            if not band.count:
                continue
            origin = label * LEVELS
            offset = self.total - N * origin
            single_side = abs(N * band.total - band.count * offset)
            if 0 < offset < N * (LEVELS - 1):
                assert self.crossing is None
                self.crossing = label
                lower = single_side
                upper_scaled = (
                    ((LEVELS - 1) * band.count - band.total) * offset
                    + band.total * (N * (LEVELS - 1) - offset)
                )
            else:
                exact += single_side

        if self.heavy is not None:
            for low, count in enumerate(self.extra):
                value = self.heavy * LEVELS + low
                exact += count * abs(N * value - self.total)

        threshold = 2 * N * self.signed - N - exact
        assert exact < 1 << 44 and -(1 << 46) < threshold < 1 << 46
        if self.crossing is None:
            return threshold > 0, "no crossing"
        assert 0 <= (LEVELS - 1) * lower <= upper_scaled < 1 << 50
        if screen and threshold <= lower:
            return False, "lower"
        if screen and (LEVELS - 1) * threshold > upper_scaled:
            return True, "upper"
        deviation = self.replay(self.crossing)
        assert lower <= deviation and (LEVELS - 1) * deviation <= upper_scaled
        return threshold > deviation, "replay"


def decision(values: list[int], signs: list[int]) -> tuple[bool, int]:
    """Integer oracle from the positive part of the mean-centred vector."""
    total = sum(values)
    dot = sum(value * sign for value, sign in zip(values, signs, strict=True))
    deviation = 2 * sum(max(0, N * value - total) for value in values)
    margin = 2 * N * dot - deviation - N
    return margin > 0, margin


def near_threshold(negative: bool) -> list[int]:
    centre = 32 * LEVELS + 5
    values = [centre] * N
    for pos, delta in [(0, 4), (1, -4), (2, 3), (4, -3)]:
        values[pos] += delta
    if negative:
        values[6] += 1
        values[8] -= 1
    return values


def inputs():
    alternating = [1, -1] * CAP
    yield "barely_positive", near_threshold(False), alternating
    yield "barely_negative", near_threshold(True), alternating
    yield "all_high", [4095] * N, alternating
    yield "zero", [0] * N, alternating
    yield "coherent", [2096, 2064] * CAP, alternating
    centre = 32 * LEVELS + 5
    yield "full_replay", [centre] * CAP + [centre - 64, centre + 64] * (CAP // 2), alternating
    rng = Random(829)
    signs = alternating.copy()
    rng.shuffle(signs)
    yield "spread", [rng.randrange(4096) for _ in range(N)], signs
    yield "interleaved", [(i % 5) * 64 + rng.randrange(64) for i in range(N)], signs
    for size in (5461, 5462, 10923, CAP - 1, CAP, CAP + 1):
        centre = 32 * LEVELS + 27
        values = [centre + rng.randrange(-8, 9) for _ in range(size)]
        values += [centre - 64, centre + 64] * ((N - size) // 2)
        if len(values) < N:
            values.append(centre + 64)
        rng.shuffle(values)
        yield f"fragment_{size}", values, signs


def evaluate(values: list[int], signs: list[int]) -> dict:
    assert len(values) == N and sum(signs) == 0
    reference, margin = decision(values, signs)
    handler = Handler()
    for value, sign in zip(values, signs, strict=True):
        handler.append(value, sign)
    screened, reason = handler.finish(True)
    screened_reads = handler.reads
    handler.crossing = None
    handler.reads = 0
    replayed, _ = handler.finish(False)
    assert reference == screened == replayed
    assert len(handler.words) <= N * 6 // WORD_BITS
    assert handler.peak_decode <= 3 and handler.reads <= CAP * 6 // WORD_BITS
    return {
        "positive": reference,
        "scaled_margin": margin,
        "crossing": handler.crossing,
        "overflow_bin": handler.heavy,
        "overflow_count": sum(handler.extra),
        "extension_pages": len(handler.previous),
        "writes": len(handler.words),
        "forced_reads": handler.reads,
        "screen": reason,
        "screened_reads": screened_reads,
        "maximum_decode": handler.peak_decode,
    }


def audit() -> dict:
    # Bound any direct contiguous partition with absolute counts and
    # per-range offset sums, even granting free addressing and control.
    for width in range(1, 17):
        entry = N.bit_length() + (N * (width - 1)).bit_length()
        assert 16 * entry >= 37 * width
    assert 37 * (4096 // 16) > LIMIT
    assert 37 * (4096 // 16) == 9472
    m, d = N // 8, 4095 // 3
    states = comb(m + d, d)
    denominator = (m * d + 1) * (2 * m * d + 1)
    minimum_bits = ((states - 1) // denominator).bit_length()
    assert minimum_bits > LIMIT
    local_bits = GROUPS * (16 + 21 + 15 + 4) + SPARES * 4
    local_bits += LEVELS * 16 + 7 + 4 + 56 + 256
    assert local_bits <= LIMIT
    return {
        "working_bits_per_lane": local_bits,
        "working_limit": LIMIT,
        "no_replay_bit_floor": minimum_bits,
        "reserved_bytes_per_lane": SCRATCH * 2,
        "reserved_bytes_128_lanes": SCRATCH * 2 * 128,
        "input_ticks": N,
        "handler_tick_ceiling": N + FIXED_TICKS + CAP * 6 // WORD_BITS,
        "direct_range_tick_floor": N + N * 5 // WORD_BITS - 6,
        "packed_scan_ticks_before_overhead": N + N * 12 // WORD_BITS,
    }


def main() -> None:
    cases = {name: evaluate(values, signs) for name, values, signs in inputs()}
    for name, expected in (("barely_positive", N), ("barely_negative", -N)):
        assert cases[name]["scaled_margin"] == expected
        assert cases[name]["screen"] == "replay"
    assert cases["coherent"]["screen"] == "upper"
    assert cases["full_replay"]["forced_reads"] == 12288
    assert cases["full_replay"]["writes"] == 24576
    limits = audit()
    result = {"bounds": limits, "cases": cases}
    Path("range-replay.json").write_text(json.dumps(result, indent=4) + "\n")
    print(limits)
    print(f"Checked {len(cases)} deterministic streams with and without screening")


if __name__ == "__main__":
    main()
