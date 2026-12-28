"""Independently verify optimal common schedules and the best static portfolios."""

from fractions import Fraction
from functools import cache
import json
from pathlib import Path
import sys

from pbqp_tape_check import load


def deadlines(data, limit, strict=False):
    for graph, (row, volume) in data.items():
        d = (min(row)*limit.numerator-int(strict))//limit.denominator
        if volume > d:
            yield graph, (d, {j: w for j, w in enumerate(row) if w <= d})


def reject(data, b, limit, core):
    """Anything strictly faster must serve these graphs by the stated cuts."""
    rows = dict(deadlines(data, limit, True))
    cuts = tuple(core["cuts"])
    assert cuts and all(isinstance(t, int) and t > 0 for t in cuts)
    constraints = []
    for g in core["graphs"]:
        d, prices = rows[g]
        constraints.append([(j, tuple(max(0, w-max(0, d-t)) for t in cuts))
                            for j, w in prices.items()])
    constraints.sort(key=lambda c: (len(c), -min((sum(v) for j, v in c), default=0)))

    @cache
    def possible(i, used):
        if i == len(constraints):
            return True
        changes = []
        for j, need in constraints[i]:
            updates = []
            for t, old, target in zip(cuts, used, need, strict=True):
                row = old[:j]+(max(old[j], target),)+old[j+1:]
                if sum(row) > t*b:
                    break
                updates.append(row)
            else:
                if tuple(updates) == used:
                    return possible(i+1, used)
                changes.append(tuple(updates))
        return any(possible(i+1, v) for v in changes)

    assert not possible(0, ((0,)*32,)*len(cuts))
    return possible.cache_info().currsize


def construct(data, picks, b, limit):
    """Generate an actual legal timetable. Its replay certifies the upper bound."""
    rows = dict(deadlines(data, limit))
    return timetable(rows, picks, b)


def timetable(rows, picks, b):
    """Issue a single unit of each selected order per round until its last milestone."""
    assert picks.keys() == rows.keys()
    due = {}
    for g in sorted(rows, key=lambda g: rows[g][0]):
        d, prices = rows[g]
        j = picks[g]
        assert type(j) is int and j in prices
        dates = due.setdefault(j, [])
        dates.extend([d]*max(0, prices[j]-len(dates)))
    for dates in due.values():
        for i in reversed(range(len(dates)-1)):
            dates[i] = min(dates[i], dates[i+1]-1)
    times = [[] for _ in range(32)]
    round_id = 0
    while ready := sorted((ds[len(times[j])], j) for j, ds in due.items()
                          if len(times[j]) < len(ds)):
        round_id += 1
        assert ready[0][0] >= round_id
        for _, j in ready[:b]:
            times[j].append(round_id)
    return times


def static(rows, b):
    """Find a hitting set of at most b fixed orders, or prove that none exists."""
    masks = sorted({sum(1 << j for j in c) for d, c in rows.values()}, key=int.bit_count)
    tight = []
    for m in masks:
        if not any((old & m) == old for old in tight):
            tight.append(m)

    @cache
    def cover(todo, budget):
        if not todo:
            return ()
        if not budget or not todo[0]:
            return None
        bits = todo[0]
        while bits:
            bit = bits & -bits
            rest = cover(tuple(m for m in todo if not (m & bit)), budget-1)
            if rest is not None:
                return (bit.bit_length()-1, *rest)
            bits -= bit
        return None

    return cover(tuple(tight), b)


def best_static(data, b):
    values = sorted({Fraction(w, min(row)) for row, v in data.values()
                     for w in (*row, v) if w <= v})
    lo, hi = -1, len(values)-1
    while hi-lo > 1:
        mid = (lo+hi)//2
        if static(dict(deadlines(data, values[mid])), b) is not None:
            hi = mid
        else:
            lo = mid
    target = values[hi]
    assert static(dict(deadlines(data, target, True)), b) is None
    ids = static(dict(deadlines(data, target)), b)
    assert ids is not None
    return target, sorted(ids)


def outcome(rows, times, ids):
    dynamic, fixed, earlier, later = [], [], 0, 0
    for row, v in rows:
        scheduled = min([v]+[steps[w-1] for steps, w in zip(times, row, strict=True)
                             if w <= len(steps)])
        reference = min([v]+[row[j] for j in ids])
        earlier += scheduled < reference
        later += scheduled > reference
        dynamic.append(Fraction(scheduled, min(row)))
        fixed.append(Fraction(reference, min(row)))
    return dict(pausable=str(max(dynamic)), static=str(max(fixed)),
                earlier=earlier, later=later, ties=len(rows)-earlier-later)


def audit(results):
    data = load()
    assert len(data) == 4224 and set(results) == {"4", "5", "6"}
    summary = {}
    for workers, entry in sorted(results.items()):
        b = int(workers)-1
        value = Fraction(entry["factor"])
        states = reject(data, b, value, entry["core"])
        times = construct(data, entry["assignment"], b, value)
        target, ids = best_static(data, b)
        report = outcome(data.values(), times, ids)
        assert Fraction(report["pausable"]) == value and Fraction(report["static"]) == target
        print(workers, states, report, ids, flush=True)
        summary[workers] = dict(report, states=states, fixed=ids,
                                backups=sum(bool(ts) for ts in times))
    return summary


if __name__ == "__main__":
    result = audit(json.loads(Path(sys.argv[1]).read_bytes()))
    if len(sys.argv) > 2:
        assert result == json.loads(Path(sys.argv[2]).read_bytes())
    else:
        Path("ratios.json").write_text(json.dumps(result, indent=2)+"\n")
