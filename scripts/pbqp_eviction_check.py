"""Audit the worker and memory limits independently of the optimizer."""

import json
from pathlib import Path
import sys

from pbqp_cutoff_check import pack
from pbqp_tape_check import load


def eviction(rows, record):
    """Audit the common timeline before stopping any graph at its first proof."""
    lanes = record["lanes"]
    assert len(lanes) == 4
    slots = {}
    for lane in lanes:
        free = 0
        for start, end, j, attempt in lane:
            assert all(type(x) is int for x in (start, end, j, attempt))
            assert free <= start < end and 0 <= j < 32 and attempt >= 0
            slots.setdefault((j, attempt), []).append((start, end))
            free = end
    service = {}
    for (j, _), runs in slots.items():
        runs.sort()
        assert all(e <= t for (_, e), (t, _) in zip(runs, runs[1:]))
        service.setdefault(j, []).append((runs[0][0], runs[-1][1],
                                          sum(e-t for t, e in runs)))
    peak = 0
    repeats = 0
    for intervals in service.values():
        intervals.sort()
        assert all(e <= t for (_, e, _), (t, _, _) in zip(intervals, intervals[1:]))
        repeats += sum(n for _, _, n in intervals) - max(n for _, _, n in intervals)
        for t, _, _ in intervals:
            peak = max(peak, sum(a <= t < b for jobs in service.values()
                                 for a, b, _ in jobs))
    assert peak == 5 and len(service) == 7 and repeats == record["repeated"]
    for counts, volume in rows.values():
        deadline = 2*min(counts)
        if volume > deadline:
            assert any(sum(max(0, min(deadline, end)-start) for start, end in runs)
                       >= counts[j] for (j, _), runs in slots.items())
    print("Five workers, six states and eight rules. Repeated work", repeats)
    print("Service intervals", service)


def lower_bound(rows):
    witness = ("taesd3/481", "taesd3/1222", "taesd3/1701", "taef1/750",
               "taef1/1082", "taef1/932", "taef1/1241", "taef1/1375",
               "taef1/1184", "taef1/1646", "taef1/1316", "taef1/232")
    ok, visited = pack(rows, witness, 6, restarts=True, repeat_limit=266)
    assert not ok
    print("Twelve graphs require 267 repeated expansions.", visited, "states")


def joint_price(rows, path, cost):
    from pbqp_joint_cuts import cover, menus, obligations

    proofs = json.loads(path.read_bytes())
    choices = menus(rows)
    assert len(choices) == 4 and [tuple(x["menu"]) for x in proofs] == choices
    for menu, case in zip(choices, proofs, strict=True):
        assert case["cap"] == cost-1
        table = obligations(rows, menu)
        tasks = {g: table[g] for g in case["cases"]}
        assert json.loads(json.dumps(tasks)) == case["cases"]
        solution, visited = cover(tasks, cost-1)
        assert solution is None and visited == case["visited"]
        print(menu, len(tasks), "graphs exclude", cost-1, "in", visited, "states")


if __name__ == "__main__":
    data = load()
    assert len(data) == 4224
    lower_bound(data)
    schedule = json.loads(Path(sys.argv[1]).read_text())
    eviction(data, schedule)
    if len(sys.argv) > 2:
        joint_price(data, Path(sys.argv[2]), schedule["repeated"])
