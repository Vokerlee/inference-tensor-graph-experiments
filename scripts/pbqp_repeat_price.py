"""Lower bounds from packing the live intervals of root attempts.

Trim an attempt to its longest winning prefix and move its steps to
the front of the interval. Keep at most one attempt of each length per
order. Merging overlapping equal-order runs and removing redundant
shorter ones cannot increase the repeated work. We can now forget
workers altogether, retaining only the five live backup slots.
"""

import json
from pathlib import Path
from time import monotonic

from ortools.sat.python import cp_model

from pbqp_eviction import ROOT
from pbqp_tape_check import load


def compact(data, subset, *, order_cap=None, budget=None, seconds=6):
    model = cp_model.CpModel()
    cases, sizes = {}, {}
    for graph in subset:
        w, v = data[graph]
        limit = 2*min(w)
        assert v > limit
        cases[graph] = {j: (n, limit-n) for j, n in enumerate(w) if n <= limit}
        for j, (n, slack) in cases[graph].items():
            times = sizes.setdefault(j, {})
            times[n] = max(slack, times.get(n, 0))

    slots, costs, enabled, jobs = [], [], [], {}
    for j, times in sorted(sizes.items()):
        any_longer = 0
        for n in sorted(times, reverse=True):
            on = model.new_bool_var("")
            start = model.new_int_var(0, times[n], "")
            model.add(start == 0).only_enforce_if(on.Not())
            slot = model.new_optional_fixed_size_interval_var(start, n, on, "")
            slots.append(slot)
            active = model.new_bool_var("")
            model.add_max_equality(active, [on, any_longer])
            costs.append(n*(on+any_longer-active))
            any_longer = active
            for (order, length), (selected, later) in jobs.items():
                if j == order:
                    model.add(start+n <= later).only_enforce_if([on, selected])
            jobs[j, n] = on, start
        enabled.append(any_longer)
    if order_cap is not None:
        model.add(sum(enabled) <= order_cap)
    model.add_cumulative(slots, [1]*len(slots), 5)
    for targets in cases.values():
        hits = []
        for (j, n), (on, start) in jobs.items():
            if j in targets and n >= targets[j][0]:
                hit = model.new_bool_var("")
                model.add_implication(hit, on)
                model.add(start <= targets[j][1]).only_enforce_if(hit)
                hits.append(hit)
        model.add_bool_or(hits)
    if budget is not None:
        model.add(sum(costs) <= budget)
    else:
        model.minimize(sum(costs))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = seconds
    solver.parameters.num_search_workers = 1
    status = solver.solve(model)
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        packed = sorted((solver.value(start), j, n)
                        for (j, n), (on, start) in jobs.items() if solver.value(on))
        return solver.status_name(status), solver.value(sum(costs)), packed
    return solver.status_name(status), None, []


def separate(data, core, order_cap):
    start_time = monotonic()
    size = 0
    known = list(core)
    while monotonic()-start_time < 48:
        status, value, jobs = compact(data, known, order_cap=order_cap)
        print("pack", order_cap, len(known), status, value, flush=True)
        if not jobs:
            break
        if status == "OPTIMAL":
            size = value
        misses = []
        for g, (w, v) in data.items():
            lim = 2*min(w)
            if v > lim and not any(w[j] <= n and t+w[j] <= lim for t, j, n in jobs):
                assert g not in known
                misses.append((sum(x <= lim for x in w), lim, g))
        if not misses or size >= 1741:
            print("example", jobs, flush=True)
            break
        known.extend(g for _, _, g in sorted(misses)[:2])
    if size > 0:
        step = len(known)//2
        while step and monotonic()-start_time < 90:
            for i in reversed(range(0, len(known), step)):
                trial = known[:i]+known[i+step:]
                if trial and compact(data, trial, order_cap=order_cap, budget=size-1,
                                     seconds=1)[0] == "INFEASIBLE":
                    known = trial
            step //= 2
    print("witness", order_cap, size, known, flush=True)
    return dict(order_cap=order_cap, lower=size, core=known, last=jobs)


if __name__ == "__main__":
    data = load()
    cases = json.loads((ROOT / "cutoffs.json").read_text())["combined"]
    sample = next(x["core"] for x in cases if x["workers"] == 6)
    result = []
    for order_cap in (None, 7):
        result.append(separate(data, sample, order_cap))
        Path("price.json").write_text(json.dumps(result, indent=2)+"\n")
        if result[-1]["lower"] == 1741:
            break
