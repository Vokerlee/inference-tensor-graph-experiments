"""An exact interval model for serial PBQP runs with unlimited restarts.

Each attempt starts at the root and receives no partial work from other
attempts. A worker is reserved for volume. Other workers follow a common
timetable, identical for all graphs until a first proof completes.
"""

from collections import defaultdict
import json
from pathlib import Path
from time import monotonic

from ortools.sat.python import cp_model

from pbqp_tape_check import load


def schedule(rows, workers, seconds, *, copies=None, menu=None):
    """Use a finite number of attempt slots. Optional caps give upper bounds only."""
    choices = defaultdict(dict)
    for name, (work, volume) in rows.items():
        limit = 2*min(work)
        if volume > limit:
            for j, count in enumerate(work):
                if count <= limit and (menu is None or j in menu):
                    choices[name][j] = (count, limit-count)
            if not choices[name]:
                return dict(workers=workers, status="INFEASIBLE")

    model = cp_model.CpModel()
    horizon = max(w+s for case in choices.values() for w, s in case.values())
    attempts, options = [], defaultdict(list)
    for j in sorted({k for case in choices.values() for k in case}):
        possible = {g: case[j] for g, case in choices.items() if j in case}
        sizes = sorted({w for w, _ in possible.values()})
        # Trim each job to its largest assigned requirement. Overlapping
        # repeats can be joined and trimmed again, since the earlier run
        # has already reached every level reached by the later one.
        # Subsequent useful runs therefore have strictly increasing lengths.
        slots = len(sizes) if copies is None else min(len(sizes), copies)
        for k in range(slots):
            on = model.new_bool_var("")
            start = model.new_int_var(0, horizon, "")
            end = model.new_int_var(0, horizon, "")
            length = model.new_int_var_from_domain(cp_model.Domain.from_values([0]+sizes[k:]), "")
            model.add(length == 0).only_enforce_if(on.Not())
            job = model.new_optional_interval_var(start, length, end, on, "")
            if k:
                model.add_implication(on, previous)
                model.add(start >= last).only_enforce_if(on)
                model.add(length > smaller).only_enforce_if(on)
            attempts.append((job, start, length, j, on))
            assigned = []
            for name, (w, slack) in possible.items():
                flag = model.new_bool_var("")
                model.add_implication(flag, on)
                model.add(start <= slack).only_enforce_if(flag)
                assigned.append(w*flag)
                options[name].append(flag)
            model.add_max_equality(length, assigned)
            model.add(length > 0).only_enforce_if(on)
            previous, last, smaller = on, end, length
    for flags in options.values():
        model.add_exactly_one(flags)
    model.add_cumulative([x[0] for x in attempts], [1]*len(attempts), workers-1)
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = seconds
    solver.parameters.num_search_workers = 1
    status = solver.solve(model)
    result = dict(workers=workers, status=solver.status_name(status))
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        jobs = sorted((solver.value(t), j, solver.value(w)) for _, t, w, j, on in attempts
                      if solver.boolean_value(on))
        result["attempts"] = len(jobs)
        result["jobs"] = jobs
        audit(rows, workers, jobs)
    return result


def audit(rows, workers, jobs):
    # Count overlaps at job starts. Replayed progress is never carried over.
    for t, j, w in jobs:
        assert t >= 0 and w > 0
        live = [k for s, k, v in jobs if s <= t < s+v]
        assert len(live) == len(set(live)) <= workers-1
    for counts, vol in rows.values():
        first = min([vol]+[t+counts[j] for t, j, w in jobs if counts[j] <= w])
        assert first <= 2*min(counts)


def shorten(rows, workers, limit):
    kept = [g for g, (w, v) in rows.items() if v > 2*min(w)]
    kept.sort(key=lambda g: sum(c <= 2*min(rows[g][0]) for c in rows[g][0]))
    step = len(kept)//2
    while step and monotonic() < limit:
        for i in reversed(range(0, len(kept), step)):
            if monotonic() >= limit:
                break
            names = kept[:i]+kept[i+step:]
            if not names:
                continue
            trial = schedule({g: rows[g] for g in names}, workers, 0.9)
            if trial["status"] == "INFEASIBLE":
                kept = names
        step //= 2
    return kept


def grow(rows, sample, workers):
    """Prove infeasibility only on unrestricted subproblems."""
    names = list(sample)
    misses = {}
    until = monotonic()+40
    while monotonic() < until:
        result = schedule({g: rows[g] for g in names}, workers, 6)
        if result["status"] == "INFEASIBLE":
            subset = shorten({g: rows[g] for g in names}, workers, monotonic()+36)
            return dict(workers=workers, status=result["status"], core=subset)
        if "jobs" not in result:
            return dict(workers=workers, status="UNKNOWN", size=len(names))
        outstanding = []
        for g, (w, v) in rows.items():
            limit = 2*min(w)
            if v <= limit or any(w[j] <= length and start+w[j] <= limit
                                 for start, j, length in result["jobs"]):
                continue
            misses[g] = misses.get(g, 0)+1
            outstanding.append((sum(x <= limit for x in w), -misses[g], limit, g))
        if not outstanding:
            audit(rows, workers, result["jobs"])
            return result
        names.extend(g for _, _, _, g in sorted(outstanding)[:2])
    return dict(workers=workers, status="UNKNOWN", size=len(names))


if __name__ == "__main__":
    data = load()
    base = Path("reports/statistics/2026-12-28-pbqp-geometry/races/cutoffs")
    original = json.loads((base/"cutoffs.json").read_bytes())["combined"]
    sample = next(row["core"] for row in original if row["workers"] == 6)
    report = {"eleven": schedule({g: data[g] for g in sample}, 6, 8)}
    print("original obstruction with restarts", report["eleven"], flush=True)
    fixed = {0, 3, 6, 14, 15, 17, 20}
    for count in (5, 6):
        result = grow(data, sample, count)
        print("unrestricted", count, result, flush=True)
        if result["status"] == "UNKNOWN":
            for cap, rules in [(2, fixed), (4, fixed), (2, None)]:
                candidate = schedule(data, count, 18, copies=cap, menu=rules)
                print("attempt cap", cap, rules, candidate["status"], flush=True)
                if "jobs" in candidate:
                    result = candidate
                    break
        report[str(count)] = result
        Path("restarts.json").write_text(json.dumps(report, indent=2)+"\n")
        if "jobs" in result:
            break
