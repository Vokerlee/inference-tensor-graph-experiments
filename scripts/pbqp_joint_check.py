"""Check the three matching PBQP bounds in the archived joint construction."""

import json
from pathlib import Path
import sys

from pbqp_cutoff_check import check, check_resident, impossible, pack
from pbqp_tape_check import charge, load


def read(path):
    return json.loads(path.read_bytes())


def restart_timetable(rows, jobs, lanes):
    """No prefix from a discarded attempt can count toward its replacement."""
    for start, j, length in jobs:
        assert all(type(x) is int for x in (start, j, length))
        assert start >= 0 and length > 0 and 0 <= j < 32
        running = [order for t, order, w in jobs if t <= start < t+w]
        assert len(running) == len(set(running)) <= lanes
    for counts, volume in rows.values():
        finished = [t+counts[j] for t, j, w in jobs if counts[j] <= w]
        assert min([volume]+finished) <= 2*min(counts)


def check_joint(root):
    rows = load()
    assert len(rows) == 4224
    # Seven disjoint backup sets on graphs where volume is too slow.
    disjoint = set()
    for graph in (299, 460, 750, 808, 761, 105, 1892):
        work, vol = rows[f"taef1/{graph}"]
        limit = 2*min(work)
        choices = {j for j, w in enumerate(work) if w <= limit}
        assert vol > limit and choices and choices.isdisjoint(disjoint)
        disjoint.update(choices)

    # Six backup states are necessary by interval compaction.
    cases = read(root/"cutoffs.json")["combined"]
    core = next(x["core"] for x in cases if x["workers"] == 6)
    assert len(set(core)) == len(core) == 11
    impossible(rows, core, 6)
    # A two-order control: run order 0 for one step, order 1 for two,
    # then start order 0 from scratch for four. One interval each fails.
    example = {"a": ([1, 9], 10), "b": ([9, 2], 10), "c": ([4, 9], 10)}
    assert not pack(example, example, 2, restarts=False)[0]
    assert pack(example, example, 2, restarts=True)[0]
    feasible, visited = pack(rows, core, 6, restarts=True)
    assert feasible
    restarts = read(root/"restarts.json")
    restart_timetable({g: rows[g] for g in core}, restarts["eleven"]["jobs"], 5)
    new_core = restarts["5"]["core"]
    assert len(set(new_core)) == len(new_core) == 14
    possible, states = pack(rows, new_core, 5, restarts=True)
    assert not possible
    jobs = restarts["6"]["jobs"]
    assert len({j for _, j, _ in jobs}) == 7
    restart_timetable(rows, jobs, 5)
    print("With discards, eleven graphs fit in five backup slots.", visited, "states")
    print("Fourteen graphs exclude four backup slots even with discards.", states, "states")
    print("All 4224 fit in five backup slots with", len(jobs), "attempts.")
    upper = next(x for x in cases if x["workers"] == 7)
    check(rows, upper)

    # Even freely shared workers need five lanes with volume eligible.
    bound = read(root.parent/"schedules/tapes.json")["taef1"]["free"]
    assert bound["lanes"] == 5
    charge(rows, bound, "free", 5)
    pinned = read(root/"pinned.json")["combined"]
    assert pinned["workers"] == 5
    check(rows, pinned, pinned=True)

    # Demand all three upper bounds from one and the same timetable.
    lanes = next(r["lanes"] for r in read(root/"resident.json") if "lanes" in r)
    assert len({j for lane in lanes for _, _, j in lane}) == 7
    check_resident(rows, lanes)
    print("Including volume: 8 orders, 7 live states and 5 workers, simultaneously.")


if __name__ == "__main__":
    check_joint(Path(sys.argv[1]))
