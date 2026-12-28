"""Find common PBQP cutoffs with one uninterrupted interval per order.

Volume runs on a separate worker. An optional interval is a serial
fixed-order proof attempt. A graph may use it if the attempt receives
enough work and starts early enough. Enforce at most p-1 attempts at any
instant. Coloring the intervals in start order supplies actual workers.
"""

import json
from pathlib import Path

from ortools.sat.python import cp_model

from pbqp_tape_check import load


def alternatives(rows):
    for counts, volume in rows.values():
        deadline = 2*min(counts)
        if volume > deadline:
            yield [(j, cost, deadline-cost) for j, cost in enumerate(counts)
                   if cost <= deadline]


def schedule(rows, workers, *, minimize=True):
    model = cp_model.CpModel()
    cases = list(alternatives(rows))
    count = len(next(iter(rows.values()))[0])
    limit = max(cost+slack for choices in cases for _, cost, slack in choices)
    intervals, orders = [], []
    for j in range(count):
        options = [(cost, slack) for choices in cases for k, cost, slack in choices if k == j]
        if not options:
            continue
        present = model.new_bool_var(f"use{j}")
        begin = model.new_int_var(0, max(s for _, s in options), f"start{j}")
        sizes = sorted({0} | {cost for cost, _ in options})
        work = model.new_int_var_from_domain(cp_model.Domain.from_values(sizes), f"work{j}")
        end = model.new_int_var(0, limit, f"end{j}")
        model.add(work == 0).only_enforce_if(present.Not())
        model.add(work >= 1).only_enforce_if(present)
        intervals.append(model.new_optional_interval_var(begin, work, end, present, f"job{j}"))
        orders.append((j, begin, work, present))

    variables = {j: (begin, work) for j, begin, work, _ in orders}
    for graph, choices in enumerate(cases):
        winner = []
        for j, cost, slack in choices:
            begin, work = variables[j]
            selected = model.new_bool_var(f"w{graph}_{j}")
            model.add(begin <= slack).only_enforce_if(selected)
            model.add(work >= cost).only_enforce_if(selected)
            winner.append(selected)
        model.add_exactly_one(winner)
    capacity = workers-1
    model.add_cumulative(intervals, [1]*len(intervals), capacity)
    if minimize:
        model.minimize(sum(on for _, _, _, on in orders))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 22
    solver.parameters.num_search_workers = 1
    status = solver.solve(model)
    result = dict(workers=workers, status=solver.status_name(status))
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return result

    # Left-justify each lane. Earlier attempts can only help their deadlines.
    jobs = sorted((solver.value(t), j, solver.value(w)) for j, t, w, on in orders
                  if solver.value(on))
    lanes = [[] for _ in range(capacity)]
    finish = [0]*capacity
    for t, j, w in jobs:
        free = min(range(capacity), key=finish.__getitem__)
        assert finish[free] <= t
        lanes[free].append([j, w])
        finish[free] += w
    result.update(lanes=lanes, attempts=len(jobs))
    return result


def obstruction(rows, workers):
    """Delete dispensable graphs in batches, then one by one."""
    kept = [g for g, (counts, vol) in rows.items() if vol > 2*min(counts)]
    kept.sort(key=lambda g: sum(c <= 2*min(rows[g][0]) for c in rows[g][0]))
    width = len(kept)//2
    while width:
        for i in reversed(range(0, len(kept), width)):
            subset = kept[:i]+kept[i+width:]
            if not subset:
                continue
            trial = schedule({g: rows[g] for g in subset}, workers, minimize=False)
            if trial["status"] == "INFEASIBLE":
                kept = subset
        width //= 2
    return kept


if __name__ == "__main__":
    data = load()
    report = {}
    for key, lower in (("combined", 5), ("taef1", 5), ("taesd3", 4)):
        rows = {g: r for g, r in data.items() if key == "combined" or g.startswith(key+"/")}
        report[key] = []
        for workers in range(lower, lower+3):
            run = schedule(rows, workers)
            report[key].append(run)
            print(key, run, flush=True)
            if "lanes" in run:
                if workers > lower and report[key][-2]["status"] == "INFEASIBLE":
                    core = obstruction(rows, workers-1)
                    report[key][-2]["core"] = core
                    print(key, "obstruction", core, flush=True)
                break
    Path("cutoffs.json").write_text(json.dumps(report, indent=2)+"\n")
