"""Bound the total number of simultaneously live backup states with migration."""

from itertools import chain
import json
from pathlib import Path

from ortools.sat.python import cp_model

from pbqp_tape_check import load


def compact(rows, menu, warmup):
    # During the short first interval all but one backup slot may be used.
    # Afterwards no new order starts unless an existing slot is free.
    model = cp_model.CpModel()
    first, cost = warmup
    due = {}
    for work, vol in rows.values():
        deadline = 2*min(work)
        if vol > deadline and work[first] > min(cost, deadline):
            due.setdefault(deadline, []).append(work)
    selected = {j: model.new_bool_var("") for j in menu}
    model.add(sum(selected.values()) <= 6)
    used = dict.fromkeys(menu, 0)
    increments = []
    previous = 0
    for end in sorted(set(due) | {cost}):
        length = end-previous
        delta = {}
        for j in menu:
            high = model.new_int_var(0, end, "")
            step = model.new_int_var(0, length, "")
            model.add(high == used[j]+step)
            model.add(high == 0).only_enforce_if(selected[j].Not())
            used[j] = high
            delta[j] = step
        free = 3 if end <= cost else 4
        model.add(sum(delta.values()) <= length*free)
        increments.append((end, delta))
        for work in due.get(end, []):
            witnesses = []
            for j in menu:
                if work[j] <= end:
                    win = model.new_bool_var("")
                    model.add(used[j] >= work[j]).only_enforce_if(win)
                    witnesses.append(win)
            model.add_bool_or(witnesses)
        previous = end

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 20
    solver.parameters.num_search_workers = 1
    status = solver.solve(model)
    result = dict(status=solver.status_name(status), menu=menu)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return result

    # Fill three or four lanes. Keep the warmup interval on lane zero.
    lanes = [[[0, cost, first]], [], [], []]
    previous = 0
    for end, delta in increments:
        start = previous
        k = int(end <= cost)
        for j in menu:
            left = solver.value(delta[j])
            while left:
                stop = min(end, start+left)
                lanes[k].append([start, stop, j])
                left -= stop-start
                start = stop
                if start == end:
                    start = previous
                    k += 1
        previous = end
    result.update(lanes=lanes)
    return result


if __name__ == "__main__":
    data = load()
    plan = json.loads(Path("cutoffs.json").read_bytes())["combined"][-1]
    orders = sorted(j for j, _ in chain.from_iterable(plan["lanes"]))
    # The short initial interval is a candidate construction only.
    reports = []
    for menu in (orders, list(range(32))):
        run = compact(data, [j for j in menu if j != 15], (15, 18))
        print(len(menu), "orders", run["status"], flush=True)
        reports.append(run)
        if "lanes" in run:
            break
    Path("resident.json").write_text(json.dumps(reports, indent=2)+"\n")
