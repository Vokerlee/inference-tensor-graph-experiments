"""Minimize worst completion relative to the 32-order reference at fixed parallelism.

One worker runs volume without interruption. Every backup is a serial, freely
pausable traversal with its own progress. Treat all graphs as one training set.
"""

from fractions import Fraction
import json
from pathlib import Path
from time import monotonic

from ortools.sat.python import cp_model

from pbqp_tape_check import load


DATA = {g: (min(row), v, row) for g, (row, v) in load().items()}


def demands(ratio, strict):
    rows = {}
    for g, (m, volume, work) in DATA.items():
        d = (m*ratio.numerator-int(strict))//ratio.denominator
        if d < volume:
            rows[g] = (d, {j: c for j, c in enumerate(work) if c <= d})
    return rows


def forced(w, d, t):
    return max(0, w-max(0, d-t))


def peaks(rows, picks, b):
    for t in {d for d, _ in rows.values()}:
        need = [0]*32
        for g, j in picks.items():
            d, work = rows[g]
            need[j] = max(need[j], forced(work[j], d, t))
        if sum(need) > b*t:
            yield sum(need)-b*t, t


def solve(rows, b, cuts, seconds):
    if any(not opts for d, opts in rows.values()):
        return None
    model = cp_model.CpModel()
    choices = {g: {j: model.new_bool_var("") for j in opts} for g, (d, opts) in rows.items()}
    for row in choices.values():
        model.add_exactly_one(row.values())
    for t in sorted(cuts):
        levels = [model.new_int_var(0, t, "") for _ in range(32)]
        for g, (d, opts) in rows.items():
            for j, w in opts.items():
                k = forced(w, d, t)
                if k:
                    model.add(levels[j] >= k).only_enforce_if(choices[g][j])
        model.add(sum(levels) <= b*t)
    engine = cp_model.CpSolver()
    engine.parameters.num_workers = 1
    engine.parameters.max_time_in_seconds = seconds
    status = engine.solve(model)
    if status == cp_model.INFEASIBLE:
        return None
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise TimeoutError("no decision from CP-SAT")
    return {g: next(j for j, bit in row.items() if engine.value(bit)) for g, row in choices.items()}


def trial(b, ratio, strict, prior, end):
    rows = demands(ratio, strict)
    cuts = set(prior)
    while monotonic() < end:
        picks = solve(rows, b, cuts, 6)
        if picks is None:
            return None, cuts
        bad = sorted(peaks(rows, picks, b), reverse=True)
        if not bad:
            return picks, cuts
        cuts.update(t for _, t in bad[:4])
    raise TimeoutError("separation budget")


def obstruction(ratio, b, used, end):
    rows, cuts = demands(ratio, True), sorted(used)

    def rejected(subset, times):
        if not subset or monotonic() >= end:
            return False
        try:
            return solve(subset, b, times, 0.8) is None
        except TimeoutError:
            return False

    for size in (12, 3, 1):
        for start in reversed(range(0, len(cuts), size)):
            fewer = cuts[:start]+cuts[start+size:]
            if rejected(rows, fewer):
                cuts = fewer
    for size in (64, 16, 4, 1):
        keys = list(rows)
        for start in range(0, len(keys), size):
            skip = set(keys[start:start+size])
            fewer = {g: value for g, value in rows.items() if g not in skip}
            if rejected(fewer, cuts):
                rows = fewer
    return dict(graphs=list(rows), cuts=cuts)


def fit(b):
    begin = monotonic()
    low, high = Fraction(1), Fraction(4)
    picks = None
    cuts = {300, 2400, 3600, 7306, 13200, 64000}
    for epoch in range(48):
        # The next distinct deadline vector occurs on an integer multiple
        # of 1/m_g. Restrict to graphs still able to miss at the lower end.
        next_ratio = min(Fraction(int(m*low)+1, m) for m, v, _ in DATA.values() if v > low*m)
        strict = next_ratio >= high
        if strict and picks is not None:
            break
        r = high if picks is None else max(next_ratio, (low+high)/2)
        r = max(Fraction(int(r*m), m) for m, v, _ in DATA.values() if v > low*m)
        result, found = trial(b, r, False, cuts, begin+72)
        print(b+1, epoch, str(r), result is not None, len(found), flush=True)
        cuts = found if len(found) < 20 else set(sorted(found)[::2])
        if result is None:
            assert picks is not None
            low = r
        else:
            high, picks = r, result
    assert picks is not None and not list(peaks(demands(high, False), picks, b))
    rejected, found = trial(b, high, True, cuts, begin+86)
    assert rejected is None
    core = obstruction(high, b, found, monotonic()+19)
    print("minimum", b+1, str(high), float(high), core, flush=True)
    return dict(factor=str(high), assignment=picks, core=core)


if __name__ == "__main__":
    results = {}
    for workers in (5, 4, 6):
        try:
            results[workers] = fit(workers-1)
        except TimeoutError as exc:
            print(workers, str(exc), flush=True)
        Path("minimax.json").write_text(json.dumps(results, indent=2)+"\n")
    assert 5 in results
