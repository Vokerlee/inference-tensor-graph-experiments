"""Audit the tied residual from cold parameters through the last integer code."""

from collections import Counter
import json
from pathlib import Path

import paired_spatial_path as path


GROUPS = 64
COUNT = GROUPS * 256
SLOTS = 550
BIAS_TICKS = 1
VECTOR_DELAY = 2


def rounded(value):
    """Hardware form uses an arithmetic shift and an even-tie increment."""
    high, low = divmod(value, 256)
    high += int(low > 128 or (low == 128 and high % 2))
    return max(0, min(high, 127))


def test_codes():
    for value in range(-65536, 65536):
        reference = min(127, max(0, round(value / 256)))
        assert rounded(value) == reference
    assert 32767 + 16 * 256 + 128 < 65536


def replay_base():
    """Check that steady intervals are cut out of the verified earlier schedule."""
    filename = "reports/statistics/2026-12-27-paired-spatial/paired-path.json"
    previous = json.loads(Path(filename).read_text())
    trace = path.score(path.trace())
    assert trace == previous["trace"]
    assert path.check_wavefront() == previous["pe"]
    assert path.storage() == previous["storage_bytes"]
    assert path.GROUPS == 4 and path.PERIOD == 2048 and path.TILES == 256
    assert trace["drain_period"] == trace["issue_period"] == path.PERIOD
    # Maximal panel lifetime is below two groups. Each internal port and
    # address pattern repeats modulo two groups after relabeling tile IDs.
    first_store = trace["first"]["store"]
    first_issue = trace["first"]["issue"]
    first_result = trace["first"]["return"]
    first_read = trace["first"]["collect"]
    assert first_issue - first_store == first_read - first_result == path.PERIOD
    assert first_read - first_issue == path.PERIOD + path.DELAY + 1
    return trace


def addresses():
    """The source feeds two row-major spatial positions to the ring per tick."""
    positions = [4 * i + j for i in (1, 2) for j in (1, 2)]
    writes = [position // 2 for position in positions]
    assert writes == [2, 3, 4, 5]
    return positions, writes


def run_fifo(trace, slots, advance):
    """The skip port is single access. A staging register serves two 64-lane reads."""
    positions, offsets = addresses()
    begin = trace["first"]["produce"] + BIAS_TICKS
    output = trace["first"]["drain"] + BIAS_TICKS
    # Check basic port feasibility before testing the register schedule.
    for tick in range(output - advance, output - advance + 4):
        if (tick - begin) % 8 in offsets:
            return dict(rejected="port", tick=tick)
    # Values are tile IDs and original source coordinates, not numeric activations.
    memory = {}
    regs = {}
    occupancy = Counter()
    peak = words = ports = 0
    last = -1
    for tick in range(begin, output + 8 * COUNT):
        src, a = divmod(tick - begin, 8)
        load, b = divmod(tick - output + advance, 8)
        dest, c = divmod(tick - output, 8)
        store = 0 <= src < COUNT and a in offsets
        read = 0 <= load < COUNT and b < 4
        if store and read:
            return dict(rejected="port", tick=tick)
        if store:
            j = offsets.index(a)
            slot = (src % slots, j)
            if slot in memory:
                return dict(rejected="overwrite", tick=tick)
            memory[slot] = (src, positions[j])
            peak = max(peak, len(memory))
            ports += 1
        if read:
            if b in regs:
                return dict(rejected="busy_register", tick=tick)
            regs[b] = memory.pop((load % slots, b))
            ports += 1
        if 0 <= dest < COUNT:
            j = c // 2
            assert regs[j] == (dest, positions[j])
            assert not (read and b == j)
            if c % 2:
                del regs[j]
            finish = tick + VECTOR_DELAY
            assert last < 0 or finish == last + 1
            last = finish
            words += 64
        occupancy[len(regs)] += 1
    assert not memory and not regs
    assert words == COUNT * 4 * 128 and ports == COUNT * 8
    return dict(peak_records=peak, port_ticks=ports, words=words,
                first=output + VECTOR_DELAY, end=last + 1,
                max_staging_registers=max(occupancy))


def footprint():
    base = path.storage()
    # Reserve 2 KiB in addition to the FIFO for four staging registers,
    # 128 signed biases and registered arithmetic/control.
    argument = base["charged_to_arguments"] - base["carry"] + 512 * SLOTS + 2048
    result = base["results"]
    source = COUNT * (2048 + 512) + base["weights"] + 256
    assert max(argument, result) <= 2 * 1024**2
    assert source <= 64 * 1024**2
    return dict(argument=argument, result=result, global_bytes=source)


def main():
    test_codes()
    trace = replay_base()
    valid = run_fifo(trace, SLOTS, 3)
    small = run_fifo(trace, SLOTS - 1, 3)
    late = run_fifo(trace, SLOTS, 0)
    assert small["rejected"] == "overwrite" and late["rejected"] == "port"
    assert valid["peak_records"] == 4 * SLOTS and valid["end"] == 136500
    expense = valid["end"] - 8 * COUNT
    first = next(g for g in range(1, GROUPS + 1)
                 if expense + g * path.PERIOD < 17 * g * path.TILES // 2)
    assert first == 43
    report = dict(groups=GROUPS, patches=COUNT, service=valid,
                  smaller=small, no_advance=late, bytes=footprint(),
                  fixed_ticks=expense, first_strict_groups=first,
                  ordinary_lower=17 * COUNT // 2,
                  proven_slack_ticks=17 * COUNT // 2 - valid["end"])
    Path("residual-finish.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
