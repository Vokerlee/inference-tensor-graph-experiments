"""Fit exact four-lane timetables with periodic backup service charges.

The volume worker is continuous. Each other lane spends s expansion-equivalent
rounds, then performs Q expansions of one order. First proofs stop immediately.
"""

from collections import defaultdict
import json
from pathlib import Path
from time import monotonic

from ortools.sat.python import cp_model

from pbqp_tape_check import load


def alternatives(data, size, fee):
    for graph, (row, volume) in data.items():
        deadline = 2*min(row)
        if deadline < volume:
            opts = {}
            for j, work in enumerate(row):
                count = (work+size-1)//size
                last = (deadline+size*count-work)//(size+fee)
                if count <= last:
                    opts[j] = count, last
            yield graph, opts


def assigned(rows, cuts):
    model = cp_model.CpModel()
    edges = defaultdict(dict)
    for graph, opts in rows.items():
        if not opts:
            return None
        edges[graph] = {j: model.new_bool_var("") for j in opts}
        model.add_exactly_one(edges[graph].values())
    for t in sorted(cuts):
        cap = [model.new_int_var(0, t, "") for _ in range(32)]
        for g, opts in rows.items():
            for j, (k, d) in opts.items():
                forced = k-max(0, d-t)
                if forced > 0:
                    model.add(cap[j] >= forced).only_enforce_if(edges[g][j])
        model.add(sum(cap) <= 4*t)
    engine = cp_model.CpSolver()
    engine.parameters.num_workers = 1
    engine.parameters.max_time_in_seconds = 5
    status = engine.solve(model)
    if status == cp_model.INFEASIBLE:
        return None
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise TimeoutError("inconclusive frame assignment")
    return {g: next(j for j, x in opts.items() if engine.value(x)) for g, opts in edges.items()}


def attempt(rows, cuts):
    while True:
        picks = assigned(rows, cuts)
        if picks is None:
            return None
        due = [(j, *rows[g][j]) for g, j in picks.items()]
        violations = []
        for t in {d for _, _, d in due}:
            cap = [0]*32
            for j, k, d in due:
                cap[j] = max(cap[j], k-max(0, d-t))
            if sum(cap) > 4*t:
                violations.append((sum(cap)-4*t, t))
        if not violations:
            return picks
        cuts.update(t for _, t in sorted(violations, reverse=True)[:3])


def obstruction(rows, cuts):
    if any(not opts for opts in rows.values()):
        return dict(cuts=[], graphs=[next(g for g in rows if not rows[g])])
    for t in sorted(cuts):
        if assigned(rows, {t}) is None:
            cuts = {t}
            break
    for t in sorted(cuts):
        if len(cuts) > 1 and assigned(rows, cuts-{t}) is None:
            cuts.remove(t)
    for step in (48, 12, 3, 1):
        keys = list(rows)
        for start in reversed(range(0, len(keys), step)):
            skip = set(keys[start:start+step])
            fewer = {g: opts for g, opts in rows.items() if g not in skip}
            if fewer and assigned(fewer, cuts) is None:
                rows = fewer
    return dict(cuts=sorted(cuts), graphs=list(rows))


def frontier(data, size):
    lo = -1
    hi = 1+min(min(row) for row, v in data.values() if v > 2*min(row))
    winner = None
    cuts = {max(1, t//size) for t in (7266, 7306, 3600)}
    while hi-lo > 1:
        fee = (lo+hi)//2
        rows = dict(alternatives(data, size, fee))
        picks = attempt(rows, cuts)
        if picks is None:
            hi = fee
        else:
            lo, winner = fee, picks
    rows = dict(alternatives(data, size, hi))
    assert attempt(rows, cuts) is None
    return dict(fee=lo, assignment=winner, core=obstruction(rows, cuts))


if __name__ == "__main__":
    start = monotonic()
    graphs = load()
    results = {}
    for exponent in range(14):
        size = 1 << exponent
        item = results[size] = frontier(graphs, size)
        core = item["core"]
        print(size, item["fee"], len(core["graphs"]), core["cuts"],
              round(monotonic()-start, 2), flush=True)
        Path("frames.json").write_text(json.dumps(results, indent=2)+"\n")
