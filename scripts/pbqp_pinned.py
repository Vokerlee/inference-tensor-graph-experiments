"""Find common cutoffs allowing pauses but forbidding migration of search state."""

from collections import defaultdict
import json
from pathlib import Path

from ortools.sat.python import cp_model

from pbqp_tape_check import load


def schedule(rows, capacity, *, numerator=2, denominator=1, first_only=False):
    # A chosen witness creates a milestone at its deadline on a single lane.
    model = cp_model.CpModel()
    def deadline(work):
        return numerator * min(work) // denominator

    cases = sorted((deadline(w), name, w) for name, (w, v) in rows.items()
                   if v > deadline(w))
    if not cases:
        return dict(workers=capacity+1, status="OPTIMAL",
                    lanes=[[] for _ in range(capacity)], attempts=0)
    horizon = cases[-1][0]
    workers = range(capacity)
    assigned = {}
    milestones = defaultdict(list)
    winners = {}
    for due, name, costs in cases:
        choices = []
        for order, work in enumerate(costs):
            if work > due:
                continue
            if order not in assigned:
                flags = [model.new_bool_var("") for _ in workers]
                model.add_at_most_one(flags)
                if not assigned:
                    # Any first used order may be on lane zero. An unused
                    # order has no lane, so also forbid the other lanes.
                    for flag in flags[1:]:
                        model.add(flag == 0)
                assigned[order] = flags
            for lane, enabled in enumerate(assigned[order]):
                wins = model.new_bool_var("")
                model.add_implication(wins, enabled)
                milestones[due, lane].append((order, work, wins))
                winners[name, order, lane] = wins
                choices.append(wins)
        model.add_exactly_one(choices)

    # Work due on one lane is the sum of prefix maxima, one per order.
    service = [dict() for _ in workers]
    for due in sorted({d for d, _, _ in cases}):
        for lane in workers:
            for j, work, wins in milestones[due, lane]:
                value = model.new_int_var(0, horizon, "")
                model.add(value >= service[lane].get(j, 0))
                model.add(value >= work).only_enforce_if(wins)
                service[lane][j] = value
            model.add(sum(service[lane].values()) <= due)
    if not first_only:
        model.minimize(sum(sum(flags) for flags in assigned.values()))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 22
    solver.parameters.num_search_workers = 1
    status = solver.solve(model)
    result = dict(workers=capacity+1, status=solver.status_name(status))
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return result

    # Earliest deadline first, with adjacent pieces of the same order joined.
    lanes = [[] for _ in workers]
    given = defaultdict(int)
    for (name, j, lane), flag in winners.items():
        if not solver.boolean_value(flag):
            continue
        need = rows[name][0][j]
        delta = need-given[j]
        if delta <= 0:
            continue
        given[j] = need
        jobs = lanes[lane]
        if jobs and jobs[-1][0] == j:
            jobs[-1][1] += delta
        else:
            jobs.append([j, delta])
    result.update(lanes=lanes, attempts=len(given))
    return result


if __name__ == "__main__":
    data = load()
    report = {}
    for key, minimum in (("combined", 5), ("taef1", 5), ("taesd3", 4)):
        rows = {g: r for g, r in data.items() if key == "combined" or g.startswith(key+"/")}
        report[key] = schedule(rows, minimum-1)
        print(key, report[key], flush=True)
    Path("pinned.json").write_text(json.dumps(report, indent=2)+"\n")
