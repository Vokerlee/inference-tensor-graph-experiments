"""Separate individually attainable static finishes at the minimax ratio.

Each certificate defines a single timetable covering every hard deadline.
Successive runs target only as yet uncovered individual finishes. Their
number is a construction cost, not a minimum cover.
"""

import json
from pathlib import Path
from time import monotonic

from pbqp_loss_bound import verify
from pbqp_preserve import excess, optimize
from pbqp_preserve_check import load, requirements
from pbqp_minimax_check import timetable


SOURCE = Path("reports/statistics/2026-12-28-pbqp-geometry/races/schedules/preserve.json")


def find():
    original = json.loads(SOURCE.read_bytes())
    hard, soft = requirements(load(), original)
    remaining = verify(SOURCE) - original["preserved"].keys()
    cuts = set(original["history"][-1][0])
    schedules = []
    end = monotonic()+180
    while remaining and monotonic() < end:
        rows = hard, {g: soft[g] for g in sorted(remaining)}
        selected, status, bound = optimize(rows, 4, sorted(cuts), None)
        if selected is None:
            raise TimeoutError(status)
        mandatory, elective = selected
        keep = {g: j for g, j in elective.items() if j != -1}
        print("target", len(remaining), "preserved", len(keep), "cuts",
              len(cuts), "lower", bound, status, flush=True)
        if not keep:
            break
        bad = sorted(excess(rows, selected, 4), reverse=True)
        if bad:
            cuts.update(t for _, t in bad[:8])
            continue
        timetable(hard | {g: soft[g] for g in keep}, mandatory | keep, 4)
        schedules.append(dict(required=mandatory, preserved=keep))
        remaining -= keep.keys()
    print("unresolved", len(remaining), sorted(remaining), flush=True)
    return dict(schedules=schedules, remaining=sorted(remaining), cuts=sorted(cuts))


if __name__ == "__main__":
    Path("individual.json").write_text(json.dumps(find(), indent=2)+"\n")
