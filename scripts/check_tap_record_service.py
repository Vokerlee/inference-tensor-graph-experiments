"""Verify aligned line service for a raster, two delayed tap streams and a skip."""

import argparse
import json
from dataclasses import dataclass
from heapq import merge
from pathlib import Path


SIDE = 1024
SITES = SIDE**2
LINE = 256
STEP = SIDE + 1
LEAD = 12
TAPS = (SIDE, 2 * SIDE)
SKIP = 3 * STEP
CODE = 41
RAW = 128
WORK = 6


def ceil_ratio(n, d):
    return (n + d - 1) // d


@dataclass(frozen=True)
class Field:
    name: str
    width: int
    start: int
    delays: tuple

    @property
    def slots(self):
        return 1 + ceil_ratio((max(self.delays) + 1) * self.width, LINE)


@dataclass(frozen=True)
class Stream:
    field: Field
    delay: int  # zero identifies the writer

    @property
    def lines(self):
        sites = SITES - (SIDE if self.delay == TAPS[1] else 0)
        lines, rem = divmod(sites * self.field.width, LINE)
        assert not rem
        return lines

    @property
    def staging(self):
        # Carry, a crossing line and the demand over a full service horizon.
        return 2 + ceil_ratio((LEAD + 1) * self.field.width, LINE)

    def releases(self, index):
        start = self.field.start
        width = self.field.width
        if self.delay:
            first = start + self.delay - LEAD
            for line in range(self.lines):
                yield first + (line * LINE) // width, index, line
        else:
            for line in range(self.lines):
                yield start + ceil_ratio((line + 1) * LINE, width), index, line


def layout(first, extra=0, duplicate=False):
    if duplicate or extra:
        yield Field("tap", first, 0, TAPS if duplicate else TAPS + (SKIP,))
        if extra:
            yield Field("bypass", extra, 0, (SKIP,))
    else:
        yield Field("raw", RAW, 0, TAPS + (SKIP,))
    for level in (1, 2):
        yield Field(f"stage{level}", CODE, level * STEP, TAPS)


def run(first, extra=0, duplicate=False):
    fields = list(layout(first, extra, duplicate))
    streams = [Stream(f, d) for f in fields for d in (0, *f.delays)]
    # Uniform interior reservation. Early and late unused slots are not banked.
    rate = sum(s.field.width for s in streams)
    assert rate * LEAD >= LINE * (len(streams) + 1)
    tags = {f.name: [-1] * f.slots for f in fields}
    stores = [tags[s.field.name] for s in streams]
    jobs = merge(*(s.releases(i) for i, s in enumerate(streams)))
    next_slot, max_wait, transfers = 0, 0, 0
    for release, index, line in jobs:
        # The number of available slots before tick t is floor(rate * t / LINE).
        slot = max(next_slot, release * rate // LINE)
        issue = ((slot + 1) * LINE - 1) // rate
        next_slot = slot + 1
        assert release <= issue < release + LEAD
        store = stores[index]
        address = line % len(store)
        if streams[index].delay:
            assert store[address] == line, (issue, index, line, store[address])
        else:
            store[address] = line
        transfers += 1
        max_wait = max(max_wait, issue - release)
    assert transfers == sum(s.lines for s in streams)
    # Count the traffic independently by site use, including top/bottom edges.
    common = 2 * CODE * (3 * SITES - SIDE)
    bypass = (SITES * (2 * extra) if duplicate else
              SITES * (2 * extra + first))
    expected = common + first * (3 * SITES - SIDE) + bypass
    assert transfers * LINE == expected
    rings = sum(f.slots for f in fields)
    staging = sum(s.staging for s in streams)
    taps = sum(ceil_ratio(9 * w, LINE) for w in (first, CODE, CODE))
    control = len(streams)
    return {
        "field_bytes": {f.name: f.width for f in fields},
        "line_reservation_per_256_ticks": rate,
        "actual_transfers": transfers,
        "external_skip_reads_bytes": RAW * SITES if duplicate and not extra else 0,
        "max_wait_ticks": max_wait,
        "ring_lines": rings,
        "staging_lines": staging,
        "window_lines": taps,
        "control_lines": control,
        "work_lines": WORK,
        "charged_bytes": LINE * (rings + staging + taps + control + WORK),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plans = {
        "raw": run(RAW),
        "two_copies": run(CODE, RAW, duplicate=True),
        "lane6": run(49, 80),
        "group20": run(41, 84),
        "group21": run(43, 80),
        "external_replay": run(CODE, duplicate=True),
    }
    assert plans["group20"]["actual_transfers"] - plans["group21"]["actual_transfers"] == 8
    for name, result in plans.items():
        print(name, result["actual_transfers"], result["charged_bytes"])
    args.output.write_text(json.dumps(plans, indent=2) + "\n")


if __name__ == "__main__":
    main()
