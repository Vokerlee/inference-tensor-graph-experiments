"""Seek a five-worker, six-state schedule with minimum repeated expansions.

The upper bound permits two attempts per fixed order and switches
only at prescribed events. A separate unrestricted obstruction uses
all 32 orders with any number of attempts and arbitrary switch times.
"""

from collections import defaultdict
import json
from pathlib import Path

from ortools.sat.python import cp_model

from pbqp_cutoff_check import pack
from pbqp_tape_check import load


ROOT = Path("reports/statistics/2026-12-28-pbqp-geometry/races/cutoffs")
ORDERS = (0, 3, 6, 14, 15, 17, 20)


def materialize(segments, solver):
    """Wrap serial expansions over four workers within each interval."""
    lanes = [[] for _ in range(4)]
    for left, right, steps in segments:
        lane, now = 0, left
        for (order, attempt), var in steps.items():
            work = solver.value(var)
            while work:
                end = min(right, now + work)
                lanes[lane].append([now, end, order, attempt])
                work -= end - now
                now = end
                if now == right:
                    lane += 1
                    now = left
    return lanes


def seek(rows, cap, seconds, *, copies=2, orders=ORDERS):
    due = defaultdict(list)
    for work, volume in rows.values():
        deadline = 2 * min(work)
        if volume > deadline:
            due[deadline].append(work)
    grid = {0, 18, 31, 108, 137, 267, 285, 404, 462, 851, 1474, 1741,
            1759, 1878, 1920, 2187, 2586}
    events = sorted(set(due) | grid)
    m = cp_model.CpModel()
    attempts = [(j, k) for j in orders for k in range(copies)]
    # Put all runs for an order on its own virtual time axis.
    # A presence interval can include pauses but never crosses
    # another attempt of this order. A zero-length interval is idle.
    live = defaultdict(list)
    stop = dict.fromkeys(orders, 0)
    for job in attempts:
        j, k = job
        start = m.new_int_var(0, len(events)-1, "")
        end = m.new_int_var(0, len(events)-1, "")
        m.add(start >= stop[j])
        m.add(start <= end)
        stop[j] = end
        for t in range(1, len(events)):
            present = m.new_bool_var("")
            before = m.new_bool_var("")
            after = m.new_bool_var("")
            m.add(start >= t).only_enforce_if(before)
            m.add(end < t).only_enforce_if(after)
            m.add(start < t).only_enforce_if(present)
            m.add(end >= t).only_enforce_if(present)
            m.add_exactly_one(present, before, after)
            live[job].append(present)
    totals = dict.fromkeys(attempts, 0)
    segments = []
    for t, (left, right) in enumerate(zip(events, events[1:])):
        span = right - left
        m.add(sum(live[a][t] for a in attempts) <= 5)
        steps = {}
        for a in attempts:
            step = m.new_int_var(0, span, "")
            m.add(step <= span * live[a][t])
            steps[a] = step
            high = m.new_int_var(0, right, "")
            m.add(high == totals[a] + step)
            totals[a] = high
        segments.append((left, right, steps))
        m.add(sum(steps.values()) <= 4 * span)
        for work in due.get(right, ()):
            hits = []
            for a, count in totals.items():
                target = work[a[0]]
                if target <= right and (a[1] == copies-1 or target <= cap):
                    hit = m.new_bool_var("")
                    m.add(count >= target).only_enforce_if(hit)
                    hits.append(hit)
            m.add_bool_or(hits)
    for j in orders:
        for k in range(copies-1):
            m.add(totals[j, k] <= totals[j, k+1])
    lost = sum(v for (_, k), v in totals.items() if k != copies-1)
    m.add(lost <= cap)
    m.minimize(lost)
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.max_time_in_seconds = seconds
    status = solver.solve(m)
    print("repeat cap", cap, solver.status_name(status), flush=True)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None
    print({k: solver.value(x) for k, x in totals.items()}, flush=True)
    return dict(repeated=solver.value(lost), lanes=materialize(segments, solver))


def lower(rows, core):
    # Every repeated-work sum below the true minimum fails this test.
    lo, hi = -1, 2000
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        ok, states = pack(rows, core, 6, restarts=True, repeat_limit=mid)
        if ok:
            hi = mid
        else:
            lo = mid
    print("core", len(core), "rules out", lo, "repeated steps", flush=True)
    return lo + 1


def portfolios(data):
    """Cover each of seven disjoint sets with one qualifying order."""
    from itertools import product

    hard = [w for w, v in data.values() if v > 2*min(w)]
    groups = []
    for channel in (299, 460, 750, 808, 761, 105, 1892):
        work, vol = data[f"taef1/{channel}"]
        assert vol > 2*min(work)
        group = [j for j, w in enumerate(work) if w <= 2*min(work)]
        assert all(set(group).isdisjoint(x) for x in groups)
        groups.append(group)
    return [sorted(orders) for orders in product(*groups)
            if all(min(w[j] for j in orders) <= 2*min(w) for w in hard)]


if __name__ == "__main__":
    data = load()
    cases = json.loads((ROOT / "cutoffs.json").read_text())["combined"]
    core = next(x["core"] for x in cases if x["workers"] == 6)
    record = dict(core=core, lower=lower(data, core))
    menus = portfolios(data)
    print("minimum menus", menus, flush=True)
    for cap in (267, 1741):
        for orders in menus:
            print("trying", orders, flush=True)
            plan = seek(data, cap, 16, orders=orders)
            if plan:
                record.update(plan)
                break
        if "lanes" in record:
            break
    Path("eviction.json").write_text(json.dumps(record, indent=2) + "\n")
