"""Check a cold strip-pair schedule from the raw input port to the exact output.

Prediction and stop condition:
Two independent strips with peak-six inputs and W4 taps should sustain
one pair per 18 ticks with a 257-tick ordinary reduction. The inverse may
instead require too many vector instructions, or ping-pong results and exact
output words may exceed memory or sink bandwidth. Verify the raw-to-output
address schedule, primitive identities, lane slots and cold finish for 8192
pairs. The decision threshold is 163840 ticks. Reject the service claim on a
single violated resource, substituted output or missed deadline. No device
performance, transfer frequency or algorithm tuning.
"""

from hashlib import sha256
import json
from pathlib import Path

from strip_circuits import CHANNELS, check_arithmetic

BASE = Path("reports/statistics/2026-12-30-inward-reductions/inward-reductions.json")
BASE_SHA = "87c563cc2c01dc7c1ffb9d28e5dd9263a8a2f7f5be4e08b2644a52ec5e78f38e"
MIB = 2 ** 20
BATCH = 128
GROUPS = 64
PAIRS = GROUPS * BATCH
ISSUES = 18
PERIOD = ISSUES * BATCH
PANEL_BYTES = 2 * CHANNELS ** 2
WEIGHTS = PANEL_BYTES * ISSUES
START = 1 + WEIGHTS // 256 + BATCH
PUT = 2 * ISSUES
ISSUE = PUT + PERIOD
RETURN = ISSUE + 257
GET = RETURN + PERIOD
COMBINE = GET + ISSUES
DIVIDE = COMBINE + ISSUES
OUTPUT = DIVIDE + ISSUES


def check_ports():
    """Each service stream has its own physical port, aligned by record ID."""
    parent = BASE.read_bytes()
    assert sha256(parent).hexdigest() == BASE_SHA
    assert json.loads(parent)["schedule"]["latency"] == RETURN - ISSUE
    assert CHANNELS == BATCH and PANEL_BYTES == 256 * BATCH
    last_use = [-1, -1]
    end = 1 + WEIGHTS // 256
    # Two local banks for arguments, two for results. At every tick
    # there is at most one access in each bank. Read and write may
    # coincide on separate banks. Record tags are verifier state.
    arguments = [[None] * PERIOD for _ in range(2)]
    results = [[None] * PERIOD for _ in range(2)]
    for visit in range(GROUPS * ISSUES):
        first = START + ISSUE + visit * BATCH
        context = visit % 2
        reload_tick = first - BATCH
        assert reload_tick >= end and reload_tick > last_use[context]
        end = first
        last_use[context] = first + BATCH - 1
    pipeline = {}
    writes = 0
    for now in range(GET + PAIRS * ISSUES):
        occupied = set()
        for stage, banks, base in (("fill", arguments, PUT), ("issue", arguments, ISSUE),
                                   ("return", results, RETURN), ("read", results, GET)):
            group, slot = divmod(now - base, PERIOD)
            if not 0 <= group < GROUPS:
                continue
            bank = group % 2
            key = id(banks), bank
            assert key not in occupied
            occupied.add(key)
            if stage in ("fill", "read"):
                row, panel = divmod(slot, ISSUES)
            else:
                panel, row = divmod(slot, BATCH)
            addr = row * ISSUES + panel
            tag = (group, row, panel)
            if stage == "fill":
                assert banks[bank][addr] is None
                banks[bank][addr] = tag
            elif stage == "return":
                assert banks[bank][addr] is None
                banks[bank][addr] = pipeline.pop(now)
            else:
                assert banks[bank][addr] == tag
                if stage == "issue":
                    pipeline[now + RETURN - ISSUE] = banks[bank][addr]
                else:
                    writes += 1
                banks[bank][addr] = None
    assert not pipeline
    assert writes == PAIRS * ISSUES
    return dict(records=writes, reloads=GROUPS * ISSUES, matrix_latency=RETURN - ISSUE,
                parent_sha256=BASE_SHA)


def check_lanes():
    # Four row lanes launch once every 12 ticks, rotating across pairs.
    # A row reads three words before its 12 consecutive operations.
    lane_free = [0] * 4
    raw_last = [0] * 2
    feature_last = [0] * 3
    for pair in range(PAIRS):
        start = pair * ISSUES
        assert start >= raw_last[pair % 2]
        assert start >= feature_last[pair % 3]
        ready = []
        for line in range(6):
            lane = (6 * pair + line) % 4
            launch = start + 3 * (line + 1)
            assert lane_free[lane] <= launch
            lane_free[lane] = launch + 12
            ready.append(launch + 12)
        raw_last[pair % 2] = max(ready)
        # One mixed row on each of the first two issues of a point.
        # Pure operands and the last issue do not need an adder.
        for point in range(6):
            mix = start + PUT + 3 * point - 1
            assert max(ready) <= mix
        feature_last[pair % 3] = start + PUT + ISSUES
    # Serial lanes per strip. The next stage starts after all operands
    # are available. With two contexts the same bank returns next pair + 1.
    assert GET + ISSUES == COMBINE
    assert COMBINE + 6 + 4 + 8 == DIVIDE
    assert DIVIDE + 4 * 4 <= OUTPUT
    assert OUTPUT + 17 <= DIVIDE + 2 * ISSUES
    return dict(front_busy=[12, 12, 12, 12], front_rotation=12,
                mix_busy=12, inverse_busy=[18, 18], division_busy=[16, 16],
                period=ISSUES)


def memory():
    # Include the 512-word reserve, local staging and temporary registers.
    # The array's internal propagation links are a separate fixed resource.
    args = dict(buffers=2 * PERIOD * 256, weights=WEIGHTS, contexts=2 * PANEL_BYTES,
                ring=512 * 256, raw=2 * 36 * CHANNELS, features=3 * 36 * CHANNELS,
                lane_state=5 * 16 * CHANNELS * 2, control=8192)
    result = dict(buffers=2 * PERIOD * 384, gather=2 * ISSUES * 512,
                  numerator=2 * 8 * 512, outputs=2 * 8 * 512,
                  lane_state=4 * 16 * 512, control=8192)
    common = dict(inputs=PAIRS * 36 * CHANNELS, weights=WEIGHTS,
                  outputs=PAIRS * 17 * CHANNELS)
    for part in (args, result, common):
        part["bytes"] = sum(part.values())
    assert max(args["bytes"], result["bytes"]) <= 2 * MIB
    assert common["bytes"] <= 64 * MIB
    assert 2 * PERIOD * 512 > 2 * MIB
    return dict(arguments=args, results=result, common=common)


def check_output():
    # 16 low bits per value followed by all 1024 high bits in one record.
    # Check the location of each bit in one output pair.
    used = set()
    for r in range(8):
        for c in range(CHANNELS):
            index = r * CHANNELS + c
            for bit in range(17):
                addr = 16 * index + bit if bit < 16 else 16384 + index
                assert addr not in used
                used.add(addr)
    assert used == set(range(17 * CHANNELS * 8))
    # One independent 128-byte sink and a 256-byte source. Source
    # preloads finish before its first raw two-site read.
    assert WEIGHTS // 256 < START and ISSUES * 256 == 36 * CHANNELS
    finish = START + OUTPUT + (PAIRS - 1) * ISSUES + 17
    lower = 20 * PAIRS
    overhead = finish - PAIRS * ISSUES
    first_batch = (overhead // (2 * BATCH) + 1) * BATCH
    assert 2 * (first_batch - BATCH) <= overhead < 2 * first_batch
    assert finish < lower < 32 * PAIRS
    return dict(pairs=PAIRS, warm_period=ISSUES, start=START,
                first_return=START + RETURN, first_output=START + OUTPUT,
                ticks=finish, cold_overhead=overhead, separate_issue_bound=lower,
                first_passing_batch=first_batch, slack=lower - finish,
                int32_sink_bound=32 * PAIRS, packed_records=17 * PAIRS)


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    result = dict(arithmetic=check_arithmetic(), ports=check_ports(), lanes=check_lanes(),
                  memory=memory(), delivery=check_output())
    Path("strip-service.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["delivery"])


if __name__ == "__main__":
    main()
