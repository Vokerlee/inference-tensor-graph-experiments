"""Check the three matching PBQP bounds in the archived joint construction."""

import json
from pathlib import Path
import sys

from pbqp_cutoff_check import check, check_resident, impossible, pack
from pbqp_tape_check import charge, load


def read(path):
    return json.loads(path.read_bytes())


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
    print("Eleven graphs with unrestricted restarts on five backup lanes:",
          "feasible" if feasible else "infeasible", visited, "states")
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
