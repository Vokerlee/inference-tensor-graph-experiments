"""Identify small obstructions by keeping only each order's longest lifetime.

Pool discarded work by order. Charge storage for one additional run
if it alone consumes over half the total repetition budget.
Therefore infeasibility is evidence for a lower bound. Independently
check candidate cores with pbqp_joint_cuts before accepting a claim.
"""

import json
from pathlib import Path
from time import monotonic

from ortools.sat.python import cp_model

from pbqp_joint_cuts import cover, menus, obligations
from pbqp_tape_check import load


def test(cases, menu, cap, seconds):
    m = cp_model.CpModel()
    deadlines = sorted({group[0][2] for group in cases.values()})
    horizon = deadlines[-1]
    loads = {d: [] for d in deadlines}
    keep, extra, intervals, lengths = {}, {}, [], []
    starts, big = {}, {}
    for j in menu:
        start = m.new_int_var(0, horizon, "")
        end = m.new_int_var(0, horizon, "")
        span = m.new_int_var(0, horizon, "")
        intervals.append(m.new_interval_var(start, span, end, ""))
        lost = m.new_int_var(0, cap, "")
        lengths.append(lost)
        early = m.new_int_var(0, horizon, "")
        big_length = m.new_int_var(0, cap, "")
        big[j] = early, big_length
        intervals.append(m.new_interval_var(early, big_length,
                                            m.new_int_var(0, horizon, ""), ""))
        m.add(early+big_length <= start)
        m.add(big_length <= lost)
        starts[j] = start
        # Shorter attempts after a longest one are redundant.
        m.add(start >= lost)
        prev, amount, repeated = 0, 0, 0
        for t in deadlines:
            main = m.new_int_var(0, t, "")
            waste = m.new_int_var(0, min(cap, t), "")
            delta = m.new_int_var(0, t-prev, "")
            used = m.new_bool_var("")
            m.add(delta == main - amount)
            m.add(delta == 0).only_enforce_if(used.Not())
            m.add(start <= t-delta).only_enforce_if(used)
            m.add(end >= prev+delta).only_enforce_if(used)
            m.add(waste >= repeated)
            m.add(delta+waste-repeated <= t-prev)
            m.add(waste <= lost)
            keep[j, t], extra[j, t] = main, waste
            loads[t].append(delta+waste-repeated)
            prev, amount, repeated = t, main, waste
        m.add(span >= amount)
        m.add(repeated == lost)
    m.add_cumulative(intervals, [1]*len(intervals), 5)
    m.add(sum(lengths) <= cap)
    prev = 0
    for t, terms in loads.items():
        m.add(sum(terms) <= 4*(t-prev))
        prev = t
    for group in cases.values():
        hits = []
        for j, w, d in group:
            hit = m.new_bool_var("")
            m.add(keep[j, d] >= w).only_enforce_if(hit)
            m.add(starts[j] <= d-w).only_enforce_if(hit)
            hits.append(hit)
            if w <= cap:
                again = m.new_bool_var("")
                m.add(extra[j, d] >= w).only_enforce_if(again)
                m.add(keep[j, horizon] > w).only_enforce_if(again)
                if 2*w > cap:
                    early, big_length = big[j]
                    m.add(early <= d-w).only_enforce_if(again)
                    m.add(big_length >= w).only_enforce_if(again)
                hits.append(again)
        m.add_bool_or(hits)
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = seconds
    solver.parameters.num_search_workers = 1
    status = solver.solve(m)
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        trace = {j: (solver.value(x.start_expr()), solver.value(x.end_expr()),
                     solver.value(keep[j, horizon]), solver.value(cost))
                 for j, x, cost in zip(menu, intervals, lengths)}
        return trace
    return solver.status_name(status)


def reduce(cases, menu, cap):
    result = test(cases, menu, cap, 6)
    print(menu, cap, result, flush=True)
    if result != "INFEASIBLE":
        return dict(menu=menu, cap=cap, candidate=result)
    current = cases
    finish = monotonic()+35
    step = (len(cases)+1)//2
    while step and monotonic() < finish:
        items = list(current)
        for i in reversed(range(0, len(items), step)):
            if monotonic() >= finish:
                break
            block = set(items[i:i+step])
            trial = {k: v for k, v in current.items() if k not in block}
            if trial and test(trial, menu, cap, 0.6) == "INFEASIBLE":
                current = trial
        step //= 2
    print(len(current), current, flush=True)
    try:
        witness, nodes = cover(current, cap, 22000)
        print("combined test", witness, nodes, flush=True)
    except TimeoutError:
        nodes = None
    return dict(menu=menu, cap=cap, cases=current, visited=nodes)


if __name__ == "__main__":
    data = load()
    result = []
    for menu in menus(data):
        cases = obligations(data, menu)
        # First isolate the deadlines with fewest eligible orders.
        small = {g: c for g, c in cases.items() if len(c) <= 2}
        print("initial", len(small), flush=True)
        record = reduce(small, menu, 1740)
        if "cases" not in record:
            record = reduce(cases, menu, 1740)
        result.append(record)
        Path("longest.json").write_text(json.dumps(result, indent=2)+"\n")
