"""Audit event-driven schedules independently of the optimizer.

The first visit on a lane is free. A new search incurs the charge after
both its state and its worker become available. Visits to a common search
are serialized, even when they migrate.
"""

from bisect import bisect_left
from collections import defaultdict
from functools import cache
from itertools import combinations
import json
from pathlib import Path
import sys

from pbqp_minimax_check import timetable
from pbqp_tape_check import load


def pinned_groups(lanes):
    groups = [set(j for j, _ in worker) for worker in lanes]
    assert len(groups) == 4 and len(set.union(*groups)) == sum(map(len, groups))
    return groups


def forced(data, ids):
    """Eligible orders among the available ones, ignoring switches."""
    for graph, (counts, volume) in data.items():
        d = 2*min(counts)
        if d < volume:
            opts = {j for j in ids if counts[j] <= d}
            assert opts
            if len(opts) == 1:
                j, = opts
                yield j, (d, counts[j], graph)


def tasks(milestones):
    """Break each order at compulsory milestones in increasing prefix order."""
    result = []
    prior = 0
    for d, length, graph in sorted(milestones):
        if length > prior:
            result.append((length-prior, d, graph))
            prior = length
    return result


def two_orders(left, right, fee):
    """Minimum completion for each shuffle prefix and last order."""
    @cache
    def best(i, j, last):
        if i+j == 0:
            return 0
        if not (i if last == 0 else j):
            return float("inf")
        length, due, _ = left[i-1] if not last else right[j-1]
        a, b = i-(last == 0), j-(last == 1)
        finish = length+min(best(a, b, last), best(a, b, 1-last)+fee)
        return finish if finish <= due else float("inf")

    return min(best(len(left), len(right), j) for j in (0, 1)) < float("inf")


def conflicts(data, ids, fee):
    by_order = defaultdict(list)
    for j, milestone in forced(data, ids):
        by_order[j].append(milestone)
    for a, b in combinations(sorted(by_order), 2):
        def fits(milestones):
            return two_orders(*(tasks(m for t, m in milestones if t == k) for k in (a, b)), fee)

        core = [(j, m) for j in (a, b) for m in by_order[j]]
        if not fits(core):
            for entry in list(core):
                candidate = [other for other in core if other != entry]
                if not fits(candidate):
                    core = candidate
            assert not fits(core)
            yield (a, b), core


def fixed(lanes):
    pinned_groups(lanes)
    for lane, jobs in enumerate(lanes):
        for j, work in jobs:
            yield lane, j, work


def from_grid(data, size, item):
    fee, picks = item["fee"], item["assignment"]
    rows = {}
    for graph, j in picks.items():
        work = data[graph][0]
        prior, last = divmod(work[j]-1, size)
        rows[graph] = (1+(2*min(work)-fee-last-1)//(size+fee), {j: prior+1})
    by_order = timetable(rows, picks, 4)
    rounds = defaultdict(list)
    for j, times in enumerate(by_order):
        for t in times:
            rounds[t].append(j)
    last = [None]*4
    for t, orders in sorted(rounds.items()):
        free = set(range(4))
        for j in sorted(orders, key=lambda x: (x not in last, x)):
            lane = last.index(j) if j in last else min(free)
            free.remove(lane)
            last[lane] = j
            yield lane, j, size


def assess(jobs, data, fee, charge_first=False, charge_repeat=False):
    lanes, release, last = [0]*4, [0]*32, [None]*4
    visits = [[] for _ in range(32)]
    changes = 0
    for lane, j, work in jobs:
        assert 0 <= lane < 4 and 0 <= j < 32 and work > 0
        switch = last[lane] is not None and last[lane] != j
        changes += switch
        pay = switch or (charge_first if last[lane] is None else charge_repeat)
        start = max(lanes[lane], release[j])+fee*pay
        lanes[lane] = release[j] = start+work
        last[lane] = j
        timeline = visits[j]
        prev = timeline[-1][0] if timeline else 0
        timeline.append((prev+work, start-prev))

    misses = []
    for graph, (row, vol) in data.items():
        d = 2*min(row)
        if vol <= d:
            continue
        finish = vol
        for w, timeline in zip(row, visits, strict=True):
            pos = bisect_left(timeline, (w,))
            if pos < len(timeline):
                finish = min(finish, timeline[pos][1]+w)
        if finish > d:
            misses.append((graph, finish-d))
    return changes, misses


def tolerance(jobs, data, **policy):
    lo, hi = 0, 1
    assert not assess(jobs, data, 0, **policy)[1]
    while not assess(jobs, data, hi, **policy)[1]:
        hi *= 2
        assert hi <= 2**30
    while hi-lo > 1:
        mid = (lo+hi)//2
        if assess(jobs, data, mid, **policy)[1]:
            hi = mid
        else:
            lo = mid
    changes, misses = assess(jobs, data, hi, **policy)
    return dict(fee=lo, changes=changes, misses_at_next=len(misses), first=misses[0])


def audit(root):
    data = load()
    base = json.loads((root / "cutoffs/pinned.json").read_bytes())["combined"]["lanes"]
    groups = pinned_groups(base)
    report = {"pinned": tolerance(list(fixed(base)), data)}
    for label, item in json.loads((root / "schedules/switches.json").read_bytes()).items():
        assert all(g <= allowed for g, allowed in zip(pinned_groups(item["lanes"]), groups, strict=True))
        result = tolerance(list(fixed(item["lanes"])), data)
        assert result["fee"] >= item["fee"]
        report[label] = result
    for label, ids in (("restricted", set.union(*groups)), ("unrestricted", range(32))):
        report[label] = {str(pair): core for pair, core in conflicts(data, ids, 1)}
    grid = json.loads((root / "schedules/frames.json").read_bytes())
    for q, item in grid.items():
        if item["fee"] < 0:
            continue
        jobs = list(from_grid(data, int(q), item))
        result = tolerance(jobs, data)
        assert result["fee"] >= item["fee"]
        if q == "128":
            report["same_jobs"] = {
                "all": tolerance(jobs, data, charge_first=True, charge_repeat=True),
                "except_first": tolerance(jobs, data, charge_repeat=True),
                "except_repeat": tolerance(jobs, data, charge_first=True),
            }
        report[q] = result
    return report


if __name__ == "__main__":
    summary = json.dumps(audit(Path(sys.argv[1])), indent=2)+"\n"
    if len(sys.argv) > 2:
        assert json.loads(summary) == json.loads(Path(sys.argv[2]).read_bytes())
    else:
        Path("event.json").write_text(summary)
    print(summary)
