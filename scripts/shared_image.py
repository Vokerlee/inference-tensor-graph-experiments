"""Replay a continuous raster through the quantization and skip interfaces.

A site token represents all 128 channels. Every source transaction reads two
adjacent aligned sites. The ring contains raw bytes, never a neighbor's codes.
"""

from collections import Counter, deque
from hashlib import sha256
import json
from pathlib import Path

from verify_staged_service import (BLOCKS, COMBINE, COUNT, FIRST_SOURCE, GROUPS,
                                   MIB, OUTPUT, PANELS, WEIGHTS, memory)

DATA = Path("reports/statistics")
HEIGHT, WIDTH = 4 * GROUPS, 4 * BLOCKS
CHANNELS = 128
PERIOD = PANELS
CONSUME = COMBINE + PERIOD  # Extra period for local quantization.
LAG, FIRST_USE = divmod(CONSUME, PERIOD)
PREFETCH = LAG - 1
CONTROL_DEPTH = 512
RING_ROWS = 512
REPORTS = {
    "2026-12-30-inward-reductions/inward-reductions.json":
        "87c563cc2c01dc7c1ffb9d28e5dd9263a8a2f7f5be4e08b2644a52ec5e78f38e",
    "2026-12-27-tied-receiver/tied-receiver.json":
        "5127d429a4355432a2a5987f47ee62f04f100a6b3af2e2c49cd110924648df85",
}


def frozen(name):
    data = (DATA / name).read_bytes()
    assert sha256(data).hexdigest() == REPORTS[name]
    return json.loads(data)


def source_site(tile, row, col):
    v, u = divmod(tile, BLOCKS)
    return (4 * v + row) * (WIDTH + 2) + 4 * u + col


def field(tile, row, pair):
    first = source_site(tile, row, 2 * pair)
    assert first % 2 == 0
    assert 0 <= first < (HEIGHT + 2) * (WIDTH + 2) - 1
    return first, first + 1


def fill_main(tile, read_source, write, forwarded):
    if tile % BLOCKS == 0:
        for index in range(18):
            pair, row = divmod(index, 6)
            write(index, index, read_source(index, tile, row, pair))
        return 18
    for tick in range(12):
        pair, row = divmod(tick, 6)
        write(tick, tick + 6, read_source(tick, tile, row, pair + 1))
    for tick in range(12, 18):
        write(tick, tick - 12, forwarded[tick])
    return 12


def fill_skip(tile, read_source, write, carry):
    """Align the four interior rows, two centers per write in ticks 18..25."""
    cold = tile % BLOCKS == 0
    fifo = deque()
    high = 0
    start, reads = (14, 3) if cold else (18, 2)
    for tick in range(start, PERIOD):
        row, offset = divmod(tick - start, reads)
        pair = offset if cold else offset + 1
        left, right = read_source(tick, tile, row + 1, pair)
        if pair:
            fifo.append((carry[row], left))
        carry[row] = right
        if tick >= 18:
            write(tick, tick, fifo.popleft())
        high = max(high, len(fifo))
    assert not fifo and high <= 2
    return PERIOD - start, high


class Front:
    """One single-access bank for each half of a 512 by 256 byte ring."""

    def __init__(self):
        self.ring = [[None] * (RING_ROWS // 2) for _ in range(2)]
        self.carry = [None] * 4
        self.scale = [None] * CONTROL_DEPTH
        self.port_histogram = Counter()
        self.reads = self.forwarded = self.peak_fifo = self.converted = 0
        self.min_lead = PERIOD
        self.last_use = [-100] * 16

    def period(self, i):
        read_bank = self.ring[(i - 1) % 2]
        write_bank = self.ring[i % 2]
        assert read_bank is not write_bank
        reads, writes, source = set(), set(), set()

        def read(tick, slot):
            assert tick not in reads
            reads.add(tick)
            owner, pair = read_bank[slot]
            assert owner == i - 1
            self.converted += 1
            return pair

        def write(tick, slot, pair):
            assert tick not in writes
            writes.add(tick)
            write_bank[slot] = (i, pair)

        def fetch(tick, tile, row, pair):
            assert tick not in source
            source.add(tick)
            return field(tile, row, pair)

        # A read issued at t emerges at t+1. Reuse its raw last pair in
        # the next tile and separately quantize it under the old scale.
        forward = {}
        if 0 <= i - 1 < COUNT:
            order = [*range(11), *range(12, 18), 11]
            assert self.scale[(i - 1) % CONTROL_DEPTH] == i - 1
            for tick, index in enumerate(order):
                pair, row = divmod(index, 6)
                raw = read(tick, index)
                assert raw == field(i - 1, row, pair)
                assert tick + 3 < PERIOD
                if pair == 2:
                    forward[tick + 1] = raw

        tile = i - LAG
        if 0 <= tile < COUNT:
            assert self.scale[tile % CONTROL_DEPTH] == tile
            for k in range(8):
                tick = k + 18
                for lane, site in enumerate(read(tick, tick)):
                    n = 2 * k + lane
                    assert site == source_site(tile, 1 + n // 4, 1 + n % 4)
                    ready = i * PERIOD + tick + 3
                    use = tile * PERIOD + CONSUME + n
                    assert self.last_use[n] < ready < use
                    self.min_lead = min(self.min_lead, use - ready)
                    self.last_use[n] = use

        normal = skip = 0
        if i < COUNT:
            normal = fill_main(i, fetch, write, forward)
            self.forwarded += 18 - normal
            # Last record at 17, at most six ticks to finish the peak test.
            assert 17 + 6 < PERIOD
            self.scale[i % CONTROL_DEPTH] = i
        tile = i - PREFETCH
        if 0 <= tile < COUNT:
            skip, high = fill_skip(tile, fetch, write, self.carry)
            self.peak_fifo = max(high, self.peak_fifo)
        assert normal + skip == len(source) <= PERIOD
        assert all(0 <= t < PERIOD for t in reads | writes | source)
        self.port_histogram[normal, skip] += 1
        self.reads += len(source)


def replay():
    assert (LAG, FIRST_USE) == (272, 23)
    assert PREFETCH % BLOCKS == 15
    front = Front()
    for period in range(COUNT + LAG):
        front.period(period)
    assert front.reads == 20 * COUNT + 10 * GROUPS
    assert front.forwarded == 6 * (COUNT - GROUPS)
    assert front.converted == 26 * COUNT
    assert front.port_histogram[18, 12] == 0
    assert front.peak_fifo == 2 and front.min_lead == 2
    return dict(period_counts={f"{a}+{b}": n
                               for (a, b), n in sorted(front.port_histogram.items())},
                raw_reads=front.reads, no_reuse_reads=30 * COUNT,
                converted_pairs=front.converted, halo_pairs=front.forwarded,
                skip_fifo_pairs=front.peak_fifo, min_skip_lead=front.min_lead,
                skip_prefetch_period=PREFETCH, skip_conversion_period=LAG,
                first_use_in_period=FIRST_USE,
                synchronized_cold_reads=18 + 12)


def check_sink():
    # Keep one byte per scale in raster order and deliver one record per row.
    prev = -1
    sites = set()
    for tile in range(COUNT):
        first = FIRST_SOURCE + tile * PERIOD + OUTPUT + PERIOD
        assert first > prev
        for position in range(16):
            y, x = divmod(tile, BLOCKS)
            index = (4 * y + position // 4) * WIDTH + 4 * x + position % 4
            assert 0 <= index < WIDTH * HEIGHT and index not in sites
            sites.add(index)
        prev = first + 15
        if tile % BLOCKS == BLOCKS - 1:
            prev += 1
    assert len(sites) == HEIGHT * WIDTH
    return prev + 1


def check_capacity():
    parent = memory()
    # Ring and transform stages included in the original allocation.
    assert parent["arguments"]["ring"] == RING_ROWS * 256
    added = dict(carry=4 * CHANNELS, fifo=2 * 256, scales=CONTROL_DEPTH,
                 comparator_pipeline=256, quantizer_pipeline=3 * 256,
                 source_latch=256, extra_control=1024)
    arg = parent["arguments"]["bytes"] + sum(added.values())
    result = parent["results"]["bytes"] + BLOCKS
    image = (HEIGHT + 2) * (WIDTH + 2) * CHANNELS
    output = HEIGHT * WIDTH * CHANNELS
    total = image + output + COUNT + WEIGHTS + 256
    assert max(arg, result) <= 2 * MIB and total <= 64 * MIB
    return dict(argument_extra=added, argument=arg, result=result,
                image=image, output=output, scale_bytes=COUNT, on_die=total)


def quantize(value, scale, d):
    magnitude, remainder = divmod(abs(value), scale)
    if 2 * remainder > scale or (2 * remainder == scale and magnitude % 2):
        magnitude += 1
    result = min(d, magnitude)
    return -result if value < 0 else result


def scalar_control(d):
    # Every signed byte value within each possible peak, without image data.
    worst = 0
    for peak in range(8 * d + 1):
        chosen = next(g for g in (1, 2, 4, 8) if peak <= g * (d + 1))
        for value in range(-peak, peak + 1):
            code = quantize(value, chosen, d)
            assert code == max(-d, min(d, round(value / chosen)))
            numerator = abs(value - chosen * code) * (d + 1)
            assert numerator <= peak
            worst += int(peak > 0 and numerator == peak)
    assert worst > 0
    return worst


def check_banks():
    data = frozen("2026-12-27-tied-receiver/tied-receiver.json")
    rows = []
    for source in ("development", "transfer"):
        for name, entry in data[source].items():
            d = entry["peak"]
            units, mass = entry["minimum_slacks"]
            assert entry["certified"] == 128
            half = d // 2
            assert (units + 7) % half == (mass + 263) % half == 0
            u, s = (units + 7) // half, (mass + 263) // half
            if d > 15:
                state = "byte overflow"
            else:
                margins = [u - 45]
                for g in (1, 2, 4, 8):
                    c = min(5, round(d / g))
                    a = int(g == 8 and d >= 13)
                    margins.extend([c * (s - 7 * c - 15) - (512 - 249 * a),
                                    c * (s - 7) - 292])
                state = "certified" if min(margins) >= 0 else "insufficient margins"
            rows.append(dict(source=source, layer=name, peak=d, units=u, mass=s,
                             classification=state))
    assert Counter(row["classification"] for row in rows) == {
        "certified": 7, "byte overflow": 2, "insufficient margins": 1}
    return rows


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    prior = frozen("2026-12-30-inward-reductions/inward-reductions.json")
    assert prior["schedule"]["latency"] == 257
    end = check_sink()
    assert end == prior["schedule"]["finish_tick"] + PERIOD + 1
    assert 30 * COUNT > 27 * COUNT > end > 26 * COUNT
    record = dict(inputs=REPORTS, source_shape=[HEIGHT + 2, WIDTH + 2, CHANNELS],
                  output_shape=[HEIGHT, WIDTH, CHANNELS],
                  traffic=replay(), storage=check_capacity(),
                  tight_scalar_cases={d: scalar_control(d) for d in range(11, 16)},
                  banks=check_banks(), finish=end, margins=dict(
                      pooled=27 * COUNT - end, quota=(163 * COUNT + 5) // 6 - end),
                  literal_dense_im2col=72 * COUNT)
    Path("shared-image.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"{end=}, {record['margins']=}")


if __name__ == "__main__":
    main()
