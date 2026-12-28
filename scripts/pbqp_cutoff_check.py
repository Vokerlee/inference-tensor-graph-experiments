"""Audit one-shot cutoffs using the complete count matrix, without the optimizer."""

import json
from functools import cache
from pathlib import Path
import sys

from pbqp_cover_check import possible
from pbqp_tape_check import load


def pack(rows, core, workers, *, restarts, repeat_limit=None):
    """Enumerate assignments to orders and earliest-due-date lane packings."""
    cases = []
    for name in core:
        costs, volume = rows[name]
        deadline = 2*min(costs)
        assert volume > deadline
        cases.append([(j, cost, deadline-cost) for j, cost in enumerate(costs)
                      if cost <= deadline])
    cases.sort(key=len)

    def packable(state):
        # On each lane an inversion of completion deadlines can be removed
        # by swapping the two consecutive jobs. Traverse all lanes in that order.
        jobs = sorted((w+s, w) for _, w, s in state)

        @cache
        def put(i, loads):
            if i == len(jobs):
                return True
            due, length = jobs[i]
            for k, start in enumerate(loads):
                if start+length > due:
                    break
                if k and loads[k-1] == start:
                    continue
                new = loads[:k]+(start+length,)+loads[k+1:]
                if put(i+1, tuple(sorted(new))):
                    return True
            return False

        return put(0, (0,)*(workers-1))

    @cache
    def can(i, state):
        if repeat_limit is not None:
            longest = {}
            total = 0
            for order, length, _ in state:
                total += length
                longest[order] = max(longest.get(order, 0), length)
            if total - sum(longest.values()) > repeat_limit:
                return False
        if not packable(state):
            return False
        if i == len(cases):
            return True
        for j, w, s in cases[i]:
            # One proof is enough per graph. Reuse an attempt if its
            # length and latest start can accommodate the new obligation.
            existing = False
            for index, (order, length, latest) in enumerate(state):
                if order != j:
                    continue
                existing = True
                update = (order, max(length, w), min(latest, s))
                merged = state[:index]+(update,)+state[index+1:]
                if can(i+1, tuple(sorted(merged))):
                    return True
            # A fresh run may discard all earlier progress. Distinct
            # attempts may overlap, which only relaxes the lower bound.
            if restarts or not existing:
                if can(i+1, tuple(sorted(state+((j, w, s),)))):
                    return True
        return False

    return can(0, ()), can.cache_info().misses


def impossible(rows, core, workers):
    feasible, visited = pack(rows, core, workers, restarts=False)
    assert not feasible
    print(len(core), "graphs exclude", workers, "workers in", visited, "states")


def check(rows, result, pinned=False):
    lanes = result["lanes"]
    assert result["workers"] == len(lanes)+1
    active = set()
    for lane in lanes:
        local = set()
        for j, w in lane:
            assert type(j) is int and 0 <= j < 32 and j not in active and (pinned or j not in local)
            assert type(w) is int and w >= 1
            local.add(j)
        active.update(local)
    assert len(active) == result["attempts"]
    buffers = []
    for lane in lanes:
        peak = 0
        seen = set()
        for i, (order, _) in enumerate(lane):
            seen.add(order)
            remaining = {j for j, _ in lane[i:]}
            peak = max(peak, len(seen & remaining))
        buffers.append(peak)
    print("resident slots", buffers, "sum", sum(buffers))
    obligations = set()
    strict, tied = 0, 0
    for costs, volume in rows.values():
        deadline = 2*min(costs)
        best = volume
        if best > deadline:
            obligations.add(tuple(j for j, c in enumerate(costs) if c <= deadline))
        for lane in lanes:
            elapsed = 0
            work = [0]*32
            for j, cutoff in lane:
                remaining = costs[j]-work[j]
                if 0 < remaining <= cutoff:
                    best = min(best, elapsed+remaining)
                work[j] += cutoff
                elapsed += cutoff
        assert best <= deadline
        strict += best < volume
        tied += best == deadline

    groups = tuple(sorted(obligations, key=lambda x: (len(x), x)))
    lower = next(k for k in range(len(active)+1) if possible(groups, k))
    print(len(rows), "graphs,", strict, "earlier proofs,", tied, "tight deadlines,",
          lower, "required distinct backup orders,", len(active), "used")


def check_resident(rows, lanes):
    assert len(lanes) == 4
    spans = {}
    pieces = []
    for lane in lanes:
        end = 0
        for a, b, j in lane:
            assert all(type(v) is int for v in (a, b, j))
            assert end <= a < b and 0 <= j < 32
            pieces.append((a, b, j))
            end = b

    progress = [0]*32
    first = {name: v for name, (_, v) in rows.items()}
    for a, b, j in sorted(pieces):
        start, previous = spans.get(j, (a, 0))
        assert previous <= a
        spans[j] = start, b
        for name, (work, _) in rows.items():
            left = work[j]-progress[j]
            if 0 < left <= b-a:
                first[name] = min(first[name], a+left)
        progress[j] += b-a

    intervals = list(spans.values())
    peak = max(sum(s <= a < t for s, t in intervals) for a, _ in intervals)
    assert peak <= 6
    assert all(first[g] <= 2*min(rows[g][0]) for g in rows)
    print("live backup peak", peak, "distinct searches", len(spans),
          "verified deadlines", len(first))


if __name__ == "__main__":
    data = load()
    assert len(data) == 4224
    report = json.loads(Path(sys.argv[1]).read_bytes())
    assert set(report) == {"taesd3", "taef1", "combined"}
    pinned = json.loads(Path(sys.argv[2]).read_bytes())
    for key, cases in report.items():
        rows = {g: r for g, r in data.items() if key == "combined" or g.startswith(key+"/")}
        for result in cases:
            if "lanes" in result:
                print(key, result["workers"], "workers")
                check(rows, result)
            else:
                print(key, result["workers"], "workers", result["status"])
        trial = pinned[key]
        print(key, "pinned", trial["status"])
        if "lanes" in trial:
            check(rows, trial, pinned=True)
    for key, cases in report.items():
        for result in cases:
            if "core" in result:
                impossible(data, result["core"], result["workers"])
    for trial in json.loads(Path(sys.argv[3]).read_bytes()):
        if "lanes" in trial:
            check_resident(data, trial["lanes"])
