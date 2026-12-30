"""Audit allocation and reverse decoding with a byte link per full page."""

import json
from pathlib import Path

import range_replay as base

WORDS = 128
PAGES = 256
RECORDS = (WORDS * 16 - 8) // 6
assert RECORDS == 340 and 8 + RECORDS * 6 == WORDS * 16


def position(count: int) -> int:
    """Count modulo 340 using one fold modulo 85 and the low two bits."""
    top = count >> 2
    # 256 = 1 (mod 85). The folded value is at most 286.
    folded = (top >> 8) + (top & 255)
    for constant in (170, 85):
        if folded >= constant:
            folded -= constant
    return (folded << 2) + (count & 3)


class Pool(base.Handler):
    pages = 0

    def append(self, value: int, sign: int) -> None:
        label, low = divmod(value, base.LEVELS)
        band = self.bands[label]
        if band.count == base.CAP:
            super().append(value, sign)
            return
        self.total += value
        self.signed += sign * value
        index = position(band.count)
        if not index:
            assert not band.fragment
            # The first page carries a dummy byte. Page zero is a valid link.
            band.fragment = band.extension
            band.extension = self.pages
            self.pages += 1
            assert self.pages <= PAGES
        word, bits = divmod(8 + 6 * index, 16)
        pending = band.fragment | (low << bits)
        if bits + 6 >= 16:
            address = WORDS * band.extension + word
            assert address not in self.words and 0 <= address < PAGES * WORDS
            self.words[address] = pending & 65535
            pending >>= 16
        band.fragment = pending
        band.total += low
        band.count += 1
        assert pending < 1 << ((bits + 6) % 16)
        assert pending < 1 << 14 and band.total < 1 << 21

    def replay(self, label: int) -> int:
        band = self.bands[label]
        remaining = band.count
        page = band.extension
        pending = band.fragment
        total = 0
        decoded = 0
        while remaining:
            size = 1 + position(remaining - 1)
            words, bits = divmod(8 + 6 * size, 16)
            for index in range(words, -1, -1):
                if index < words:
                    pending = (pending << 16) | self.words[page * WORDS + index]
                    bits += 16
                    self.reads += 1
                header = 8 if not index else 0
                count = (bits - header) // 6
                self.peak_decode = max(count, self.peak_decode)
                for _ in range(count):
                    bits -= 6
                    value = label * base.LEVELS + (pending >> bits)
                    total += abs(base.N * value - self.total)
                    decoded += 1
                    pending &= (1 << bits) - 1
            assert bits == 8
            page, pending = pending, 0
            remaining -= size
        assert decoded == band.count and not page
        return total


def check(values: list[int], signs: list[int]) -> dict:
    pool = Pool()
    for value, sign in zip(values, signs, strict=True):
        pool.append(value, sign)
    expected, _ = base.decision(values, signs)
    result, reason = pool.finish(True)
    reads = pool.reads
    pool.reads = 0
    pool.crossing = None
    forced, _ = pool.finish(False)
    assert expected == result == forced
    assert pool.reads <= 12336 and pool.peak_decode <= 3
    assert len(pool.words) <= (6 * base.N + 8 * pool.pages) // 16
    return dict(pages=pool.pages, writes=len(pool.words), screen=reason,
                screened_reads=reads, forced_reads=pool.reads, positive=result)


def main() -> None:
    for count in range(base.CAP + 1):
        assert position(count) == count % RECORDS
    streams = {name: (values, signs) for name, values, signs in base.inputs()}
    alternating = [1, -1] * base.CAP
    streams["max_pages"] = (
        [32] * base.CAP + [96] * (base.CAP - 62)
        + [64 * label + 32 for label in range(2, 64)], alternating,
    )
    for size in (1, 339, 340, 341, 342, 681, 682):
        centre = 32 * 64 + 15
        values = [centre] * size
        values.extend(([centre - 64, centre + 64] * base.CAP)[:base.N - size])
        streams[f"link_{size}"] = (values, alternating)
    cases = {name: check(*item) for name, item in streams.items()}
    assert cases["max_pages"]["pages"] == PAGES
    assert cases["barely_positive"]["screened_reads"] == 12336
    assert cases["link_341"]["forced_reads"] == WORDS
    state = 64 * (16 + 21 + 14 + 8) + 64 * 16 + 7 + 9 + 56 + 240
    assert state == 5112 and state <= base.LIMIT
    output = dict(working_bits=state, scratch_bytes_per_lane=WORDS * PAGES * 2,
                  ticks=base.N + 12336 + base.FIXED_TICKS, cases=cases)
    Path("linked-replay.json").write_text(json.dumps(output, indent=4) + "\n")
    print(f"Checked {len(cases)} streams, {state} local bits")


if __name__ == "__main__":
    main()
