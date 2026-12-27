"""Audit one proposed pair of 128 by 128 weight-stationary subarrays."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path


SIDE = 128
WAVES = 8
TILES = 256
GROUPS = 4
PERIOD = WAVES * TILES
COLD = WAVES * SIDE
DELAY = 2 * SIDE


@dataclass(frozen=True)
class Event:
    tick: int
    port: str
    task: str
    address: tuple | None = None
    content: tuple | None = None
    write: bool = False


def trace():
    """Generate an independent producer, matrix, reader and cold loader."""
    start = COLD + 32 + PERIOD
    for tick in range(COLD):
        yield Event(tick, "source", "cold")
        yield Event(tick, "weight", "cold", ("w", tick), (tick,), True)
    for wave in range(GROUPS * WAVES):
        # The PE wave runs later by row + column than the host issue.
        fill = COLD if wave == 0 else start + (wave - 1) * TILES
        for row in range(SIDE):
            w = (wave % WAVES) * SIDE + row
            yield Event(fill + row, "weight", "reload", ("w", w), (w,))
            yield Event(fill + row, f"context-{wave % 2}", "reload")
    for group in range(GROUPS):
        bank = group % 2
        for tile in range(TILES):
            index = group * TILES + tile
            active = index % 2
            for pair in range(WAVES):
                raw = COLD + WAVES * index + pair
                issue = start + PERIOD * group + TILES * pair + tile
                pack = issue + DELAY
                read = start + DELAY + 1 + PERIOD + WAVES * index + pair
                data = (index, pair)
                ring = ("ring", (index * WAVES + pair) % 512)
                x = ("arg", bank, pair, tile)
                result = ("result", bank, pair, tile)

                yield Event(raw, "source", "produce")
                yield Event(raw, "ring-write", "produce", ring, data, True)
                yield Event(raw + 8, "ring-read", "gather", ring, data)
                yield Event(raw + 8, f"input-{active}", "gather")
                yield Event(raw + 16, f"input-{active}", "horizontal")
                yield Event(raw + 16, "horizontal", "horizontal")
                yield Event(raw + 16, f"middle-{active}", "horizontal")
                yield Event(raw + 24, f"middle-{active}", "vertical")
                yield Event(raw + 24, "vertical", "vertical")
                yield Event(raw + 24, f"final-{active}", "vertical")
                yield Event(raw + 32, f"final-{active}", "store")
                yield Event(raw + 32, f"arg-{bank}", "store", x, data, True)

                yield Event(issue, f"arg-{bank}", "issue", x, data)
                yield Event(issue, "matrix", "issue")
                yield Event(issue, f"context-{pair % 2}", "issue")
                yield Event(pack, "pair", "compress")
                if pair <= 1:
                    yield Event(pack, "carry", "compress", ("carry", tile),
                                (index,), pair == 0)
                yield Event(pack + 1, f"result-{bank}", "return", result, data, True)

                yield Event(read, f"result-{bank}", "collect", result, data)
                yield Event(read, f"gather-{active}", "collect")
                yield Event(read + 8, f"gather-{active}", "reconstruct")
                yield Event(read + 8, "inverse", "reconstruct")
                yield Event(read + 8, f"answer-{active}", "reconstruct")
                yield Event(read + 16, f"answer-{active}", "drain")
                yield Event(read + 16, "sink", "drain")


def check_wavefront():
    """Prove consistent PE lifetime at every coordinate and every wave boundary."""
    start = COLD + 32 + PERIOD
    gap = TILES
    reverse_gap = TILES
    for row in range(SIDE):
        for column in range(SIDE):
            skew = row + column
            assert skew + 1 + (SIDE - 1 - column) + (SIDE - 1 - row) < DELAY
            for wave in range(GROUPS * WAVES):
                issue = start + wave * TILES
                load = COLD if wave == 0 else issue - TILES
                arrive = load + row + column
                first = issue + skew
                assert arrive < first
                gap = min(gap, first - arrive)
                if wave >= 2:
                    old_end = issue - TILES - 1 + skew
                    assert old_end < arrive
                    reverse_gap = min(reverse_gap, arrive - old_end)
    return dict(load_before_first=gap, overwrite_after_last=reverse_gap)


def score(events):
    """Check port capacity and storage lifetimes, independently of generation order."""
    memory = {}
    recent = {}
    loads = Counter()
    task_first, task_end = {}, {}
    live, high = Counter(), Counter()
    controls = defaultdict(Counter)
    issues, drains = [], []
    for e in sorted(events, key=lambda x: x.tick):
        assert recent.get(e.port, -1) < e.tick, e
        recent[e.port] = e.tick
        loads[e.port] += 1
        task_first.setdefault(e.task, e.tick)
        task_end[e.task] = e.tick + 1
        if e.port == "matrix":
            issues.append(e.tick)
        if e.port == "sink":
            drains.append(e.tick)
        if e.port.startswith("ring-"):
            controls["one_ring_access"][e.tick] += 1
        if e.port in ("source", "sink"):
            controls["one_global_port"][e.tick] += 256 if e.port == "source" else 128
        if e.port.startswith("context-"):
            controls["one_context"][e.tick] += 1
        if e.port in ("inverse", "vertical", "horizontal"):
            controls[e.port + "_one_op"][e.tick] += 2
        if e.address is None:
            continue
        kind = e.address[0]
        if e.write:
            assert e.address not in memory, e
            memory[e.address] = e.content
            live[kind] += 1
            high[kind] = max(high[kind], live[kind])
        else:
            assert memory[e.address] == e.content, e
            if kind != "w":
                del memory[e.address]
                live[kind] -= 1
    assert all(k[0] == "w" for k in memory)
    for times in (issues, drains):
        assert len(times) == GROUPS * PERIOD
        assert times == list(range(times[0], times[0] + len(times)))
    assert drains[-1] + 1 == COLD + 32 + PERIOD + DELAY + 1 + PERIOD + 16 + GROUPS * PERIOD
    conflicts = {key: sum(v > (256 if key == "one_global_port" else 1)
                          for v in group.values()) for key, group in controls.items()}
    assert min(conflicts.values()) > 0
    return dict(first=task_first, end_exclusive=task_end,
                live_records=high, busy_ticks=loads, collisions=conflicts,
                issue_period=issues[TILES * WAVES] - issues[0],
                drain_period=drains[TILES * WAVES] - drains[0])


def storage():
    x = 2 * PERIOD * 256
    w = COLD * 256
    contexts = 2 * SIDE * 256
    ring = 512 * 256
    carry = TILES * SIDE * 2 // 8
    results = 2 * PERIOD * 512
    # Inverse output scratch allows 18-bit working values, padded to 32 bits.
    scratch = 2 * (3 * 16 * SIDE + WAVES * 512 + 4 * SIDE * 4)
    arguments = x + w + contexts + ring + carry + scratch
    assert max(arguments, results) <= 2 * 1024**2
    source = GROUPS * PERIOD * (256 + 128) + w
    assert source <= 64 * 1024**2
    return dict(source_and_sink=source, lhs=x, weights=w, contexts=contexts,
                ring=ring, carry=carry, scratch=scratch,
                charged_to_arguments=arguments, results=results)


if __name__ == "__main__":
    report = dict(storage_bytes=storage(), pe=check_wavefront(),
                  trace=score(trace()), tiles=TILES, groups=GROUPS)
    Path("paired-path.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
