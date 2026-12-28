"""Minimize the worst completion ratio with one permanent owner per search."""

from collections import defaultdict
from fractions import Fraction
import json
from pathlib import Path
import sys

from ortools.sat.python import cp_model

from pbqp_ownership import audit
from pbqp_tape_check import load


def solve(cases, workers, lower, upper, seconds):
    """Minimize over a subset. Every possible ratio has denominator <= M."""
    lanes = range(workers-1)
    scale = max(m for m, _, _, _ in cases)**2 + 1
    model = cp_model.CpModel()
    loss = model.new_int_var(scale*lower.numerator//lower.denominator, -(-scale*upper.numerator//upper.denominator), "")
    placement = {}
    used = [0]*len(lanes)
    assignments = []
    work = [{} for _ in lanes]
    for m, name, costs, volume in cases:
        choices = []
        if volume <= m*upper:
            alone = model.new_bool_var("")
            model.add(volume*scale <= m*loss).only_enforce_if(alone)
            choices.append(alone)
        for j, w in enumerate(costs):
            if w > m*upper:
                continue
            if j not in placement:
                flags = [model.new_bool_var("") for _ in lanes]
                model.add_at_most_one(flags)
                # Number nonempty lanes in order of first assigned search.
                for i in lanes:
                    if i:
                        model.add(flags[i] <= used[i-1])
                for i in lanes:
                    used[i] = used[i] + flags[i]
                placement[j] = flags
            for lane, owner in enumerate(placement[j]):
                pick = model.new_bool_var("")
                model.add_implication(pick, owner)
                choices.append(pick)
                assignments.append((lane, j, w, pick))
                level = model.new_int_var(0, int(m*upper), "")
                model.add(level >= work[lane].get(j, 0))
                model.add(level >= w).only_enforce_if(pick)
                work[lane][j] = level
        model.add_exactly_one(choices)
        for row in work:
            model.add(sum(row.values())*scale <= m*loss)

    model.minimize(loss)
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.max_time_in_seconds = seconds
    status = solver.solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError(solver.status_name(status))
    plan = [[] for _ in lanes]
    done = defaultdict(int)
    for lane, order, w, pick in assignments:
        if solver.value(pick) and w > done[order]:
            delta = w - done[order]
            done[order] = w
            if plan[lane] and plan[lane][-1][0] == order:
                plan[lane][-1][1] += delta
            else:
                plan[lane].append([order, delta])
    return plan, solver.status_name(status), solver.value(loss), scale


def subset(rows, workers, entry, upper):
    """A small infeasible system can certify a matching lower bound."""
    start = Fraction(entry["factor"])
    cases = sorted((min(w), name, w, v) for name, (w, v) in rows.items()
                   if v >= min(w)*start)
    core = set(entry["core"]["graphs"])
    for restricted in (True, False):
        group = [c for c in cases if not restricted or c[1] in core]
        plan, status, value, scale = solve(group, workers, start, upper, 18 if restricted else 103)
        result = {name: rows[name] for _, name, _, _ in group} if restricted else rows
        ratio = audit(result, plan, upper)
        print(workers, len(group), status, ratio, value, scale, flush=True)
        if not restricted:
            attained = Fraction(ratio)
            assert -(-attained.numerator*scale//attained.denominator) == value or status != "OPTIMAL"
            return dict(ratio=ratio, lanes=plan, status=status, objective=value, scale=scale)


if __name__ == "__main__":
    p = int(sys.argv[1])
    root = Path("reports/statistics/2026-12-28-pbqp-geometry/races/schedules")
    entry = json.loads((root / "minimax.json").read_bytes())[str(p)]
    result = subset(load(), p, entry, Fraction(12, 5) if p == 4 else Fraction(2))
    Path(f"owner-{p}.json").write_text(json.dumps(result, indent=2)+"\n")
