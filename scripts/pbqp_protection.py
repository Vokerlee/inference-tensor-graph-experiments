"""A common proof schedule with minimum worst slowdown versus a static race.

Search only the original photo matrices. The optimizer assigns a winner
to each volume miss, without variables for the individual rounds. All
reported upper bounds use exact integer demand, not the solver objective.
"""

from fractions import Fraction
import json
from pathlib import Path
import time

from ortools.sat.python import cp_model

from pbqp_tape_check import load


PROTECTED = (0, 14, 17, 20)
SCALE = 10**8


def instances():
    for name, (work, volume) in load().items():
        d = 2 * min(work)
        if volume > d:
            yield name, (d, {j: c for j, c in enumerate(work) if c <= d})


def demand(c, d, t):
    return max(0, c - max(0, d-t))


def pressure(tasks, assignment, b):
    """For each critical cut find the least ratio allowing this assignment."""
    cuts = {t for d, _ in tasks.values() for t in range(d-3, d+4) if t > 0}
    cuts.update((1, 2, 3))
    records = []
    for t in cuts:
        load = [0]*32
        for g, j in assignment.items():
            d, costs = tasks[g]
            load[j] = max(load[j], demand(costs[j], d, t))
        slack = b*t - sum(load)
        if slack < 0:
            records.append((Fraction(10**12-slack), t, -1))
        else:
            # Find the largest common service floor for the four protected orders.
            prefix = slack
            limit = t
            for k, amount in enumerate(sorted(load[j] for j in PROTECTED), 1):
                prefix += amount
                limit = min(limit, prefix//k)
            records.append((Fraction(t+1, limit+1), t, limit))
    return sorted(records, reverse=True)


def solve(tasks, b, times, strict=None, seconds=6):
    model = cp_model.CpModel()
    choices = {}
    for g, (_, row) in tasks.items():
        choices[g] = {j: model.new_bool_var("") for j in row}
        model.add_exactly_one(choices[g].values())
    if strict is None:
        rate = model.new_int_var(0, SCALE, "rate")
        model.maximize(rate)
    for t in times:
        needed = [model.new_int_var(0, t, "") for _ in range(32)]
        for g, (d, costs) in tasks.items():
            for j, c in costs.items():
                a = demand(c, d, t)
                if a:
                    model.add(needed[j] >= a).only_enforce_if(choices[g][j])
        for j in PROTECTED:
            if strict is None:
                model.add((needed[j]+1)*SCALE >= (t+1)*rate)
            else:
                model.add(needed[j] >= (t+1)*strict.denominator//strict.numerator)
        model.add(sum(needed) <= b*t)
    engine = cp_model.CpSolver()
    engine.parameters.num_workers = 1
    engine.parameters.max_time_in_seconds = seconds
    status = engine.solve(model)
    if status == cp_model.INFEASIBLE:
        return None, "excluded"
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None, engine.status_name(status)
    return {g: next(j for j, edge in row.items() if engine.value(edge))
            for g, row in choices.items()}, engine.status_name(status)


def obstruction(tasks, b, times, ratio, until):
    def excluded(rows, cuts):
        return (time.monotonic() < until and
                solve(rows, b, cuts, strict=ratio, seconds=1)[1] == "excluded")

    cuts = list(sorted(times))
    for t in sorted(times):
        trial = [x for x in cuts if x != t]
        if trial and excluded(tasks, trial):
            cuts = trial
    # Delete whole groups first, then individual obligations.
    rows = dict(tasks)
    for width in (24, 6, 1):
        keys = list(rows)
        for start in range(0, len(keys), width):
            omit = set(keys[start:start+width])
            trial = {g: v for g, v in rows.items() if g not in omit}
            if trial and excluded(trial, cuts):
                rows = trial
    return dict(graphs=list(rows), cuts=cuts)


def fit(tasks, b):
    until = time.monotonic()+82
    best, picks = None, None
    cuts = {36, 2586, 2932, 3476, 7306, 7324, 11148, 74204}
    for iteration in range(36):
        if time.monotonic() >= until:
            break
        solution, status = solve(tasks, b, sorted(cuts))
        assert solution, status
        values = pressure(tasks, solution, b)
        ratio, t, limit = values[0]
        if limit >= 0 and (best is None or ratio < best):
            best, picks = ratio, solution
        print("workers", b+1, "step", iteration, "status", status, "cuts", len(cuts),
              "worst", str(ratio), "at", t, "best", best, flush=True)
        if best is not None:
            candidate, status = solve(tasks, b, sorted(cuts), strict=best)
            if status == "excluded":
                core = obstruction(tasks, b, cuts, best, until+24)
                print("excluded smaller", b+1, best, core, flush=True)
                return dict(assignment=picks, factor=str(best), core=core)
            if candidate:
                values = pressure(tasks, candidate, b)
                ratio, t, limit = values[0]
                if limit >= 0 and ratio < best:
                    best, picks = ratio, candidate
                    continue
        additions = [t for _, t, _ in values if t not in cuts][:5]
        if not additions:
            break
        cuts.update(additions)
    return dict(assignment=picks, factor=str(best), core=None)


if __name__ == "__main__":
    data = dict(instances())
    assert len(data) == 165
    results = {str(b+1): fit(data, b) for b in (5, 4)}
    Path("protection.json").write_text(json.dumps(results, indent=2)+"\n")
