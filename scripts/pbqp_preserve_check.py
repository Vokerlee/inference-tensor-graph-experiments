"""Audit a second criterion at the five-worker minimax threshold.

The trajectory check uses the standard library only. --exclude additionally
solves a relaxed problem using deadlines on a small set of rounds.
"""

from fractions import Fraction
import json
from pathlib import Path
import sys

from pbqp_minimax_check import load, outcome, timetable


def requirements(data, record):
    ids = record["ids"]
    assert ids == [0, 16, 17, 20]
    ratio = Fraction(record["ratio"])
    assert ratio == Fraction(4607, 2333)
    hard, soft = {}, {}
    for g, (row, v) in data.items():
        d = int(ratio*min(row))
        before = min(v, *(row[j] for j in ids))
        if v > d:
            hard[g] = (d, {j: c for j, c in enumerate(row) if c <= d})
        if before < min(d, v):
            soft[g] = (before, {j: c for j, c in enumerate(row) if c <= before})
    assert (len(hard), len(soft)) == (172, 1020)
    return hard, soft


def replay(data, record, hard, soft):
    # A proof meeting a tighter individual deadline also meets its global one.
    rows = hard.copy()
    owners = record["required"].copy()
    assert owners.keys() == hard.keys()
    for g, j in record["preserved"].items():
        rows[g], owners[g] = soft[g], j
    times = timetable(rows, owners, 4)
    report = outcome(data.values(), times, record["ids"])
    assert report["pausable"] == record["ratio"]
    assert report["later"] == len(soft)-len(record["preserved"]) == 578
    print(report, flush=True)
    total = sum(bool(v) for v in times)
    print(total, "distinct backup orders", flush=True)


def exclude(hard, soft, cuts):
    """A distinct feasibility model. An order can meet several deadlines."""
    from ortools.sat.python import cp_model

    cp = cp_model.CpModel()
    levels = {}
    for t in cuts:
        assert t > 0
        # Relax the coupling between service amounts at different times.
        levels[t] = [cp.new_int_var(0, t, "") for _ in range(32)]
        cp.add(sum(levels[t]) <= 4*t)

    def candidates(deadline, choices):
        answers = []
        for j, needed in choices.items():
            success = cp.new_bool_var("")
            for t in cuts:
                if t + needed > deadline:
                    cp.add(levels[t][j] >= min(needed, t+needed-deadline)).only_enforce_if(success)
            answers.append(success)
        return answers

    for row in hard.values():
        cp.add_bool_or(candidates(*row))
    dropped = []
    for row in soft.values():
        bit = cp.new_bool_var("")
        cp.add_bool_or([*candidates(*row), bit])
        dropped.append(bit)
    cp.minimize(sum(dropped))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 110
    solver.parameters.num_workers = 1
    status = solver.solve(cp)
    print("minimum late count", solver.status_name(status), solver.objective_value,
          "lower bound", solver.best_objective_bound)
    assert status == cp_model.OPTIMAL
    assert solver.objective_value == solver.best_objective_bound == 578


if __name__ == "__main__":
    data = load()
    record = json.loads(Path(sys.argv[1]).read_bytes())
    hard, soft = requirements(data, record)
    replay(data, record, hard, soft)
    if "--exclude" in sys.argv:
        exclude(hard, soft, record["history"][-1][0])
