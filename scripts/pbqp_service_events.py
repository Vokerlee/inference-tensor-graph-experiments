"""Event-driven competition with one worker per fixed group of orders.

For each winning prefix assign a visit of the corresponding search. A
worker's elapsed time at that prefix equals its work, work on other
orders before the visit and the switching charges. Optimize one fixed
finite visit template, permitting it to stop on each worker separately.
"""

from collections import defaultdict
import json
from pathlib import Path

from ortools.sat.python import cp_model

from pbqp_tape_check import load


ROOT = Path("reports/statistics/2026-12-28-pbqp-geometry/races")
BASE = json.loads((ROOT / "cutoffs/pinned.json").read_bytes())["combined"]["lanes"]


def solve(data, templates):
    model = cp_model.CpModel()
    cases = [(2*min(w), g, w) for g, (w, v) in data.items() if v > 2*min(w)]
    horizon = max(d for d, g, w in cases)
    fee = model.new_int_var(0, horizon, "service")
    visits = defaultdict(list)
    durations = []
    enabled = []
    for orders in templates:
        lane = []
        prev = None
        served = defaultdict(list)
        for i, j in enumerate(orders):
            length = model.new_int_var(0, horizon, "")
            active = model.new_bool_var("")
            enabled.append(active)
            model.add(length >= active)
            model.add(length <= horizon*active)
            if prev is not None:
                model.add(prev >= active)
            prev = active
            spent = sum(lane)-sum(served[j])+fee*i
            served[j].append(length)
            lane.append(length)
            visits[j].append((active, spent, sum(served[j])))
        durations.append(lane)
    for deadline, graph, costs in sorted(cases):
        choices = []
        for j, times in visits.items():
            w = costs[j]
            if w > deadline:
                continue
            for active, overhead, cumulative in times:
                wins = model.new_bool_var("")
                model.add_implication(wins, active)
                model.add(overhead <= deadline-w).only_enforce_if(wins)
                model.add(cumulative >= w).only_enforce_if(wins)
                choices.append(wins)
        model.add_exactly_one(choices)
    model.maximize(fee*(1+len(enabled))-sum(enabled))
    solver = cp_model.CpSolver()
    solver.parameters.num_workers = 1
    solver.parameters.max_time_in_seconds = 42
    status = solver.solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        print(solver.status_name(status), flush=True)
        return None
    lanes = [[[j, solver.value(x)] for x, j in zip(row, ids, strict=True) if solver.value(x)]
             for row, ids in zip(durations, templates, strict=True)]
    return dict(fee=solver.value(fee), lanes=lanes, status=solver.status_name(status))


def tolerance(data, lanes):
    """Reprice a fixed schedule, allowing any eligible order to win."""
    limits = []
    for graph, (row, vol) in data.items():
        d = 2*min(row)
        if vol <= d:
            continue
        best = -1
        for lane in lanes:
            elapsed = 0
            counts = defaultdict(int)
            for i, (j, duration) in enumerate(lane):
                if counts[j] < row[j] <= counts[j]+duration:
                    slack = d-(elapsed+row[j]-counts[j])
                    if i:
                        best = max(best, slack//i)
                    elif slack >= 0:
                        best = float("inf")
                counts[j] += duration
                elapsed += duration
        limits.append((best, graph))
    return min(limits)


if __name__ == "__main__":
    data = load()
    print("original", tolerance(data, BASE), flush=True)
    templates = [[j for j, work in lane] for lane in BASE]
    results = {}
    for direction in ("original", "reversed_pair"):
        result = solve(data, templates)
        if not result:
            assert results
            continue
        limit = tolerance(data, result["lanes"])
        print(direction, result, limit, flush=True)
        assert limit[0] >= result["fee"] >= 0
        results[direction] = result
        Path("switches.json").write_text(json.dumps(results, indent=2)+"\n")
        templates[0] = [20 if j == 17 else 17 for j in templates[0]]
