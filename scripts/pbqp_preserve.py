"""Preserve individual static completion times at minimum worst PBQP slowdown."""

from fractions import Fraction
import json
from pathlib import Path
from time import monotonic

from ortools.sat.python import cp_model

from pbqp_minimax import DATA, forced


def obligations(limit, orders):
    required, voluntary = {}, {}
    for graph, (m, volume, work) in DATA.items():
        hard = int(m*limit)
        race = min(volume, *(work[j] for j in orders))
        for rows, d in ((required, hard), (voluntary, race)):
            if volume <= d or (rows is voluntary and race >= hard):
                continue
            rows[graph] = (d, {j: c for j, c in enumerate(work) if c <= d})
    return required, voluntary


def optimize(rows, b, times, prior):
    problem = cp_model.CpModel()
    levels = {t: [problem.new_int_var(0, t, "") for _ in range(32)] for t in times}
    for t, block in levels.items():
        problem.add(sum(block) <= t*b)
    options, rejected = [], {}
    for kind, tasks in enumerate(rows):
        choices = {}
        for graph, (d, allowed) in tasks.items():
            items = {j: problem.new_bool_var("") for j in allowed}
            if kind:
                rejected[graph] = items[-1] = problem.new_bool_var("")
            problem.add_exactly_one(items.values())
            choices[graph] = items
            for j, w in allowed.items():
                for t in times:
                    bound = forced(w, d, t)
                    if bound:
                        problem.add(levels[t][j] >= bound).only_enforce_if(items[j])
            if prior:
                problem.add_hint(items[prior[kind].get(graph, -1)], 1)
        options.append(choices)
    problem.minimize(sum(rejected.values()))
    solver = cp_model.CpSolver()
    solver.parameters.num_workers = 1
    solver.parameters.max_time_in_seconds = 22
    status = solver.solve(problem)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None, solver.status_name(status), None
    selected = [{g: next(j for j, bit in row.items() if solver.value(bit))
                 for g, row in group.items()} for group in options]
    return selected, solver.status_name(status), int(solver.best_objective_bound)


def excess(rows, picks, b):
    # The sum of clipped service demands minus b*t peaks at a deadline.
    by_order = [[] for _ in range(32)]
    for tasks, owners in zip(rows, picks, strict=True):
        for graph, j in owners.items():
            if j != -1:
                d, fees = tasks[graph]
                by_order[j].append((d, fees[j]))
    times = sorted({d for jobs in by_order for d, _ in jobs})
    for t in times:
        needed = sum(max((forced(w, d, t) for d, w in jobs), default=0) for jobs in by_order)
        if needed > b*t:
            yield needed-b*t, t


def fit(limit, ids):
    rows = obligations(limit, ids)
    print("obligations", list(map(len, rows)), flush=True)
    b = len(ids)
    cuts = {1, 200, 1250, 3600, 7266, 7800, 17000, 64000}
    until = monotonic()+235
    picks, floor = None, 0
    history = []
    for i in range(25):
        if monotonic() >= until:
            break
        picks, status, bound = optimize(rows, b, sorted(cuts), picks)
        if not picks:
            print(status, flush=True)
            break
        floor = max(floor, bound)
        violations = sorted(excess(rows, picks, b), reverse=True)
        losses = sum(j == -1 for j in picks[1].values())
        print(i, status, "cuts", len(cuts), "worst", violations[:2],
              "misses", losses, "lower", floor, flush=True)
        history.append([sorted(cuts), losses, floor])
        if not violations:
            return dict(ratio=str(limit), ids=ids, required=picks[0],
                        preserved={g: j for g, j in picks[1].items() if j != -1},
                        history=history)
        for lo, hi in zip((0, *sorted(cuts)), (*sorted(cuts), 10**12)):
            candidates = [(amount, t) for amount, t in violations if lo < t < hi]
            if candidates:
                cuts.add(max(candidates)[1])
    return dict(history=history)


if __name__ == "__main__":
    result = fit(Fraction(4607, 2333), [0, 16, 17, 20])
    Path("preserve.json").write_text(json.dumps(result, indent=2)+"\n")
