"""Compile a first-proof schedule with bounded storage and fresh attempts.

Each trial specifies a succession of live orders. Handoff times are free
integer variables through round 8,500. A failure for these successions
does not exclude other schedules.
"""

import json
from pathlib import Path

from ortools.sat.python import cp_model

from pbqp_tape_check import load


def phases(base, moves):
    """A move retires one search and gives its slot to a fresh attempt."""
    active = {j: (j, 0) for j in base}
    serial = dict.fromkeys(base, 0)
    yield tuple(sorted(active.values()))
    for old, new in moves:
        assert old in active and new not in active
        del active[old]
        serial[new] = serial.get(new, -1)+1
        active[new] = (new, serial[new])
        yield tuple(sorted(active.values()))


def solve(rows, moves, cutoff, seconds):
    """Allow slot handoff anywhere, including inside a deadline interval."""
    cases = {}
    for w, v in rows.values():
        deadline = 2*min(w)
        if v > deadline:
            cases.setdefault(deadline, []).append(w)

    model = cp_model.CpModel()
    windows = list(phases((0, 14, 15, 17, 20), moves))
    times = sorted(cases)
    cuts = [model.new_int_var(18, cutoff, "") for _ in moves]
    for first, last in zip(cuts, cuts[1:]):
        model.add(first+1 <= last)
    progress = {}
    grid = []
    left = 0
    for end in times:
        # Project each handoff to [left, end]. Equal endpoints imply
        # an empty intersection with that lifetime phase.
        mark = []
        if left < cutoff:
            for t in cuts:
                low = model.new_int_var(left, max(left, cutoff), "")
                model.add_max_equality(low, [left, t])
                mark_at = model.new_int_var(left, end, "")
                model.add_min_equality(mark_at, [end, low])
                mark.append(mark_at)
        windows_now = windows if mark else windows[-1:]
        for active, a, b in zip(windows_now, [left]+mark, mark+[end], strict=True):
            grant = {}
            for state in active:
                step = model.new_int_var(0, end-left, "")
                model.add(step <= b-a)
                total = model.new_int_var(0, end, "")
                model.add(total == progress.get(state, 0)+step)
                progress[state] = total
                grant[state] = step
            model.add(sum(grant.values()) <= 4*(b-a))
            grid.append((a, b, grant))
        for w in cases[end]:
            witnesses = []
            for (j, serial), work in progress.items():
                if w[j] <= end:
                    hit = model.new_bool_var("")
                    model.add(work >= w[j]).only_enforce_if(hit)
                    witnesses.append(hit)
            model.add_bool_or(witnesses)
        left = end

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = seconds
    solver.parameters.num_search_workers = 1
    status = solver.solve(model)
    result = dict(status=solver.status_name(status), moves=moves, cutoff=cutoff)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return result

    # Fill consecutive worker rows. No attempt receives more than
    # one row length, so its pieces cannot overlap in time.
    result["cuts"] = [solver.value(t) for t in cuts]
    lanes = [[] for _ in range(4)]
    for a, b, grant in grid:
        start, end = solver.value(a), solver.value(b)
        lane, t = 0, start
        for key, work in grant.items():
            remaining = solver.value(work)
            while remaining:
                stop = min(end, t+remaining)
                if lanes[lane] and lanes[lane][-1][1] == t and lanes[lane][-1][2:] == key:
                    lanes[lane][-1] = (lanes[lane][-1][0], stop, *key)
                else:
                    lanes[lane].append((t, stop, *key))
                remaining -= stop-t
                t = stop
                if t == end:
                    t = start
                    lane += 1
    result.update(lanes=lanes)
    return result


def successions():
    for order in (14, 17, 0, 20):
        yield [(15, 6), (order, 3), (3, order)]
        yield [(15, 3), (order, 6), (3, order)]
    for first, second in [(17, 14), (14, 17), (0, 14), (20, 17)]:
        yield [(15, 6), (first, 3), (second, first), (3, second)]


if __name__ == "__main__":
    rows = load()
    history = []
    for moves in successions():
        result = solve(rows, moves, 8500, 15)
        print(moves, result["status"], result.get("cuts"), flush=True)
        if "lanes" in result:
            break
        history.append(result)
    else:
        result = {"status": "No witness on the restricted patterns"}
    result["previous"] = history
    Path("recompute.json").write_text(json.dumps(result, separators=(",", ":"))+"\n")
