"""Verify a timetable whose search attempts may be discarded, then restarted."""

from collections import defaultdict
import json
from pathlib import Path
import sys

from pbqp_tape_check import load


def check(rows, result, workers=4, slots=5):
    lanes = result["lanes"]
    assert len(lanes) == workers
    attempts = defaultdict(list)
    for lane in lanes:
        end = 0
        for a, b, j, serial in lane:
            assert all(type(v) is int for v in (a, b, j, serial))
            assert end <= a < b and 0 <= j < 32 and serial >= 0
            attempts[j, serial].append((a, b))
            end = b

    # Count the slots even in intervals when their owners are paused.
    spans = [(min(p)[0], max(p)[1], j) for (j, _), p in attempts.items()]
    for a, _, _ in spans:
        active = [j for s, t, j in spans if s <= a < t]
        assert len(active) == len(set(active)) <= slots
    worst = {name: v for name, (_, v) in rows.items()}
    for (j, _), pieces in attempts.items():
        end = work = 0
        for a, b in sorted(pieces):
            assert end <= a
            for name, (counts, _) in rows.items():
                remain = counts[j]-work
                if 0 < remain <= b-a:
                    worst[name] = min(worst[name], a+remain)
            work += b-a
            end = b
    assert all(worst[name] <= 2*min(w) for name, (w, _) in rows.items())
    print(len(rows), "graphs,", len({j for j, _ in attempts}), "backup orders,",
          len(attempts), "attempts,", sum(map(len, lanes)), "intervals")


if __name__ == "__main__":
    rows = load()
    base = Path("reports/statistics/2026-12-28-pbqp-geometry/races/cutoffs")
    # Positive controls at both established endpoints of the tradeoff.
    original = json.loads((base/"resident.json").read_bytes())
    original = next(t["lanes"] for t in original if "lanes" in t)
    persistent = [[[a, b, j, 0] for a, b, j in lane] for lane in original]
    check(rows, {"lanes": persistent}, slots=6)
    restarts = json.loads((base/"restarts.json").read_bytes())["6"]["jobs"]
    lanes = [[] for _ in range(5)]
    for serial, (t, j, length) in enumerate(sorted(restarts)):
        free = next(lane for lane in lanes if not lane or lane[-1][1] <= t)
        free.append([t, t+length, j, serial])
    check(rows, {"lanes": lanes}, workers=5)
    result = json.loads(Path(sys.argv[1]).read_bytes())
    if "lanes" in result:
        check(rows, result)
    else:
        trials = result["previous"]
        assert len(trials) == 12
        assert all(t["status"] in ("UNKNOWN", "INFEASIBLE") for t in trials)
        print("No joint witness found. Restricted searches do not exclude other schedules.")
