"""Enumerate deadline assignments independently of the integer optimizer."""

from fractions import Fraction
import json
from pathlib import Path
import sys

from pbqp_tape_check import load


def cases(rows, factor):
    price = Fraction(factor)
    requests = []
    for name, (work, volume) in rows.items():
        limit = (price.numerator*min(work)-1)//price.denominator
        if volume > limit:
            requests.append((limit, name, tuple((j, w) for j, w in enumerate(work)
                                                if w <= limit)))
    return sorted(requests)


def enumerate_plans(requests, workers, budget):
    """Branch on an order and a lane. Cut an overloaded lane at any deadline."""
    times = sorted({t for t, _, _ in requests})
    ids = {t: i for i, t in enumerate(times)}
    orders = [(ids[t], choices) for t, _, choices in requests]
    remaining = [times.copy() for _ in range(workers-1)]
    required = [[0]*len(times) for _ in range(32)]
    owner = [None]*32
    calls = 0
    decisive = set()

    def search(active, used):
        nonlocal calls
        calls += 1
        if calls > budget:
            raise TimeoutError
        smallest = None
        keep = []
        for i in active:
            due, choices = orders[i]
            if any(required[j][due] >= w for j, w in choices):
                continue
            keep.append(i)
            options = []
            for j, work in choices:
                lanes = (owner[j],) if owner[j] is not None else range(min(used+1, workers-1))
                row = required[j]
                for lane in lanes:
                    slack = remaining[lane]
                    end = due
                    while end < len(row) and row[end] < work:
                        if slack[end] < work-row[end]:
                            break
                        end += 1
                    else:
                        options.append((lane, j, work, due, end))
                if smallest is not None and len(options) >= len(smallest):
                    break
            if not options:
                decisive.add(i)
                return False
            if smallest is None or len(options) < len(smallest):
                smallest, pivot = options, i
        if not keep:
            return True
        decisive.add(pivot)
        for lane, j, w, a, b in smallest:
            old_lane, owner[j] = owner[j], lane
            old = required[j][a:b]
            for t, previous in enumerate(old, a):
                required[j][t] = w
                remaining[lane][t] -= w-previous
            if search(keep, max(used, lane+1)):
                return True
            for t, previous in enumerate(old, a):
                required[j][t] = previous
                remaining[lane][t] += w-previous
            owner[j] = old_lane
        return False

    priority = sorted(range(len(requests)), key=lambda i: (len(orders[i][1]), -orders[i][0]))
    feasible = search(priority, 0)
    return feasible, calls, sorted(requests[i][1] for i in decisive)


def check(data, lanes):
    ownership = {}
    progress = {}
    for i, lane in enumerate(lanes):
        used = 0
        for order, steps in lane:
            assert 0 <= order < 32 and steps > 0
            assert ownership.setdefault(order, i) == i
            record = progress.setdefault(order, [])
            record.extend(range(used+1, used+steps+1))
            used += steps
    values = {}
    for name, (work, volume) in data.items():
        first = min([volume]+[times[work[j]-1] for j, times in progress.items()
                              if len(times) >= work[j]])
        values[name] = Fraction(first, min(work))
    return max(values.values())


def conflicting(cases, workers):
    from ortools.sat.python import cp_model

    lanes = range(workers-1)
    model = cp_model.CpModel()
    force = {}
    placement = {}
    used = [0]*len(lanes)
    work = [{} for _ in lanes]
    for deadline, name, costs in cases:
        choices = []
        for j, w in costs:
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
                level = model.new_int_var(0, deadline, "")
                model.add(level >= work[lane].get(j, 0))
                model.add(level >= w).only_enforce_if(pick)
                work[lane][j] = level
        force[name] = model.new_bool_var("")
        model.add(sum(choices) == force[name])
        for row in work:
            model.add(sum(row.values()) <= deadline)


    model.add_assumptions(list(force.values()))
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.max_time_in_seconds = 45
    status = solver.solve(model)
    if status != cp_model.INFEASIBLE:
        print(solver.status_name(status), flush=True)
        return []
    core = set(solver.sufficient_assumptions_for_infeasibility())
    return [g for g, var in force.items() if var.index in core]


if __name__ == "__main__":
    p = int(sys.argv[1])
    root = Path("reports/statistics/2026-12-28-pbqp-geometry/races/schedules")
    record = json.loads((root/"ownership"/f"owner-{p}.json").read_bytes())
    all_rows = load()
    assert len(record["lanes"]) == p-1 and len(all_rows) == 4224
    price = check(all_rows, record["lanes"])
    assert price == Fraction(record["ratio"])
    print("verified upper bound", p, price, flush=True)
    target = price if p != 6 else Fraction(15, 8)
    core = conflicting(cases(all_rows, target), p)
    if core:
        print("selected", p, target, len(core), flush=True)
        proof = dict(lower=str(target), graphs=core)
        Path(f"lower-{p}.json").write_text(json.dumps(proof, indent=2)+"\n")
        group = cases({g: all_rows[g] for g in core}, target)
        try:
            ok, calls, chosen = enumerate_plans(group, p, 300000)
        except TimeoutError:
            print("undecided", flush=True)
        else:
            assert not ok
            print("independent lower bound", p, target, len(chosen), calls, flush=True)
