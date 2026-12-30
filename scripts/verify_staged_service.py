"""Replay a cold, retiled integer projection followed by a quantized residual."""

import json
from pathlib import Path

from staged_banks import (BLOCKS, PANELS, PERIOD, SPARE, check_buffer,
                          matrix_order, order_control, tile_order)
from staged_lines import MODES, check_arithmetic

GROUPS = 96
COUNT = GROUPS * BLOCKS
MIB = 2 ** 20
PANEL_BYTES = 2 * 128**2
WEIGHTS = PANEL_BYTES * PANELS
FIRST_SOURCE = 1 + WEIGHTS // 256 + 128
ARGUMENT = 3 * PANELS
ISSUE = ARGUMENT + PERIOD
RESULT = ISSUE + 256 + 1
GATHER = RESULT + PERIOD
COMBINE = GATHER + 3 * PANELS
SKIP = (COMBINE - 18) // PANELS * PANELS + 18
OUTPUT = COMBINE + 2


def check_lines():
    # Operations within one line execute sequentially, one per tick.
    # No dependence crosses a lane until the next block interval.
    front = (("V", 6, 9), ("H", 3, 8), ("H", 4, 9))
    back = (("H", 4, 11), ("H", 3, 8), ("V", 4, 11))
    assert MODES.count("P") == 4 and MODES.count("S") == 3
    assert sum(count * cost for _, count, cost in front) == 114
    assert sum(count * cost for _, count, cost in back) == 112
    schedules = dict(front=[2 * 9 + 8] * 3 + [2 * 9] * 2,
                     back=[2 * 11] * 2 + [3 * 8] + [2 * 11] * 2)
    for name, lanes in schedules.items():
        total = sum(lanes)
        assert max(lanes) <= PANELS and 4 * PANELS < total <= 5 * PANELS
        assert total == (114 if name == "front" else 112)
    return schedules


def check_contexts():
    # Aligned stream of 128 blocks per panel. Reload order follows the
    # issue wavefront so each cell adds the same row + column skew.
    first_issue = FIRST_SOURCE + ISSUE
    last_use = [-1, -1]
    min_margin = first_issue
    previous_end = 1 + WEIGHTS // 256
    for index in range(GROUPS * PANELS):
        tick = first_issue + index * BLOCKS
        reload_tick = tick - 128
        context = index % 2
        assert reload_tick >= previous_end
        assert reload_tick > last_use[context]
        if index >= 2:
            min_margin = min(min_margin, reload_tick - last_use[context])
        last_use[context] = tick + BLOCKS - 1
        previous_end = reload_tick + 128
    assert min_margin == 1
    return min_margin


def check_global():
    # 18 records of two 128-byte input sites. The last eight contain
    # the 16 center sites. Reuse border storage for 16 final byte vectors.
    source = set()
    sink = set()
    skip_registers = [None] * 16
    for block in range(COUNT):
        base = FIRST_SOURCE + block * PANELS
        for offset in range(18):
            tick = base + offset
            assert tick not in source
            source.add(tick)
        for pair in range(8):
            tick = base + SKIP + pair
            assert tick % PANELS == (FIRST_SOURCE + 18 + pair) % PANELS
            assert tick not in source
            source.add(tick)
            for position in (2 * pair, 2 * pair + 1):
                previous = skip_registers[position]
                if previous is not None:
                    assert previous < tick
                used = base + COMBINE + position
                assert base + 10 + pair < tick < used
                skip_registers[position] = used
        for position in range(16):
            tick = base + OUTPUT + position
            assert position // 2 < 10 and tick not in sink
            sink.add(tick)
    assert len(source) == COUNT * PANELS and len(sink) == COUNT * 16
    return max(sink) + 1


def memory():
    maps = 2 * PERIOD * 2
    # Explicit ping-pong registers, plus temporary vectors for the
    # ten arithmetic lanes and fixed control reserves on each side.
    arguments = dict(payload=2 * (SPARE + 1) * 256, maps=maps, weights=WEIGHTS,
                     contexts=2 * PANEL_BYTES, ring=512 * 256,
                     stages=2 * (36 + 42 + 52) * 128,
                     temporaries=5 * 16 * 128, control=8192)
    results = dict(payload=2 * (SPARE + 1) * 512, maps=maps,
                   stages=2 * (52 + 28 + 16) * 256,
                   temporaries=5 * 16 * 256, skip=16 * 128,
                   bias=256, control=8192)
    on_die = dict(patches=COUNT * 36 * 128, weights=WEIGHTS, bias=256)
    for part in (arguments, results, on_die):
        part["bytes"] = sum(part.values())
    assert max(arguments["bytes"], results["bytes"]) <= 2 * MIB
    assert on_die["bytes"] <= 64 * MIB
    assert 2 * PERIOD * 512 > 2 * MIB
    return dict(arguments=arguments, results=results, on_die=on_die)


def test_ranges():
    path = Path("reports/statistics/2026-12-27-dense-operands/dense-operands.json")
    data = json.loads(path.read_text())
    peaks = {key: [row["peak"] for row in data[key]["layers"].values()]
             for key in ("development", "transfer")}
    hits = {key: sum(8 <= d and 8 * d <= 127 for d in values)
            for key, values in peaks.items()}
    assert hits == {"development": 3, "transfer": 5}
    return dict(peaks=peaks, admitted=hits)


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    result = dict(arithmetic=check_arithmetic(), ranges=test_ranges(), lanes=check_lines(),
                  groups=GROUPS, blocks=COUNT, memory=memory(),
                  reuse_margin=check_contexts(),
                  collisions_without_swap=order_control(),
                  arguments=check_buffer(GROUPS, tile_order, matrix_order),
                  results=check_buffer(GROUPS, matrix_order, tile_order))
    finish = check_global()
    overhead = finish - COUNT * PANELS
    staged = 27 * COUNT
    assert finish == FIRST_SOURCE + (COUNT - 1) * PANELS + OUTPUT + 16
    assert finish < staged and finish > 45 * COUNT // 2
    result.update(first_input=FIRST_SOURCE, first_issue=FIRST_SOURCE + ISSUE,
                  first_result=FIRST_SOURCE + RESULT, first_output=FIRST_SOURCE + OUTPUT,
                  finish=finish, overhead=overhead, staged_bound=staged,
                  fused_bound=45 * COUNT // 2, margin=staged - finish,
                  first_strict_groups=overhead // BLOCKS + 1,
                  old_sink_bound=32 * COUNT, ping_pong_result_bytes=2 * PERIOD * 512)
    Path("staged-service.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"{finish=} {staged=} {overhead=}")


if __name__ == "__main__":
    main()
