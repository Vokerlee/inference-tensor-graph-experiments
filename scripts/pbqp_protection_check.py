"""Audit the slowdown frontier exactly using only the archived count matrices."""

from collections import defaultdict
from fractions import Fraction
from functools import cache
import json
from pathlib import Path
import sys

from pbqp_tape_check import load


PROTECTED = (0, 14, 17, 20)


def floor_at(t, factor):
    # The kth protected unit must finish by floor(k*factor).
    return ((t+1) * factor.denominator - 1) // factor.numerator


def missed():
    rows = {}
    for graph, (counts, volume) in load().items():
        deadline = 2*min(counts)
        if volume > deadline:
            rows[graph] = deadline, {j: c for j, c in enumerate(counts) if c <= deadline}
    assert len(rows) == 165
    return rows


def replay(rows, b, ratio, winners):
    """Actually construct and check one timetable, with no numerical optimizer."""
    assert set(winners) == set(rows)
    events = defaultdict(dict)
    for graph, j in winners.items():
        d, prices = rows[graph]
        assert type(j) is int and j in prices
        events[d][j] = max(events[d].get(j, 0), prices[j])
    horizon = max(events)
    # Build deadlines for successive units in one order. Collapse overlapping
    # prefixes. Tighten successive deadlines to enforce the rate limit.
    milestones = {j: [] for j in set(winners.values()) | set(PROTECTED)}
    for t in range(1, horizon+1):
        due = events.get(t, {}).copy()
        for j in PROTECTED:
            due[j] = max(due.get(j, 0), floor_at(t, ratio))
        for j, count in due.items():
            ds = milestones[j]
            if count > len(ds):
                ds.extend([t]*(count-len(ds)))
    for due in milestones.values():
        for i in reversed(range(len(due)-1)):
            due[i] = min(due[i], due[i+1]-1)
        assert not due or due[0] > 0
    progress = {j: 0 for j in milestones}
    active = []
    for t in range(1, horizon+1):
        ready = sorted((milestones[j][n], j) for j, n in progress.items()
                       if n < len(milestones[j]))
        step = tuple(j for _, j in ready[:b])
        for j in step:
            progress[j] += 1
        active.append(step)
    assert all(progress[j] == len(due) for j, due in milestones.items())
    # Independently check the per-round exclusivity, all finite commitments,
    # and the infinite continuation, which can retain all four protected orders.
    stamps = [[] for _ in range(32)]
    done = [0]*32
    for t, step in enumerate(active, 1):
        assert len(set(step)) == len(step) <= b
        for j in step:
            done[j] += 1
            stamps[j].append(t)
        assert all(done[j] >= c for j, c in events.get(t, {}).items())
        assert all(done[j] >= floor_at(t, ratio) for j in PROTECTED)
    assert b >= len(PROTECTED) and ratio >= 1
    print("verified timetable", b+1, horizon, "rounds, then permanently protect", PROTECTED)

    return stamps, horizon


def outcome(cases, timetable, factor, label):
    stamps, last = timetable

    def finish(j, count):
        n = len(stamps[j])
        if count <= n:
            return stamps[j][count-1]
        if j in PROTECTED:
            return last + count - n
        return float("inf")

    misses = saved = lost = total = 0
    worst = Fraction()
    for w, v in cases:
        target = 2*min(w)
        static = min(v, *(w[j] for j in PROTECTED))
        time = min(v, *(finish(j, cost) for j, cost in enumerate(w)))
        assert time <= factor*static
        total += time
        saved += time < static
        lost += time > static
        misses += time > target
        worst = max(worst, Fraction(time, static))
    print("outcome", label, "misses", misses, "earlier", saved, "later", lost,
          "rounds", total, "worst vs static", worst)
    if label == "photo":
        assert misses == 0


def excluded(rows, b, ratio, core):
    """Exhaust eligible winners at one or two cuts. No schedule enumeration."""
    times = core["cuts"]
    assert times and all(t > 0 for t in times)
    # Strict improvement requires all units k with ratio*k <= t+1 by t.
    floors = [(t+1) * ratio.denominator // ratio.numerator for t in times]
    initial = tuple(tuple(q if j in PROTECTED else 0 for j in range(32)) for q in floors)
    cases = []
    for g in core["graphs"]:
        d, prices = rows[g]
        cases.append([(j, [max(0, work-max(0, d-t)) for t in times])
                      for j, work in prices.items()])
    cases.sort(key=len)

    @cache
    def search(i, used):
        if i == len(cases):
            return True
        for j, need in cases[i]:
            steps = []
            for t, at, u in zip(times, need, used, strict=True):
                following = u[:j]+(max(at, u[j]),)+u[j+1:]
                if sum(following) > b*t:
                    break
                steps.append(following)
            else:
                if search(i+1, tuple(steps)):
                    return True
        return False

    assert not search(0, initial)
    print("excluded", b+1, "strictly below", ratio, "with", len(cases), "graphs, cuts",
          times, "strict floors", floors, "search states", search.cache_info().currsize)


def verify(path):
    rows = missed()
    records = json.loads(path.read_bytes())
    for p in (6, 5):
        row = records[str(p)]
        ratio = Fraction(row["factor"])
        excluded(rows, p-1, ratio, row["core"])
        timetable = replay(rows, p-1, ratio, row["assignment"])
        outcome(load().values(), timetable, ratio, "photo")
        latent = json.loads((path.parents[1] / "latent.json").read_bytes())
        cases = [([s[i] for s in layer["counts"]], v)
                 for layer in latent["current"] for i, v in enumerate(layer["volume"])]
        assert len(cases) == 2112
        outcome(cases, timetable, ratio, "retrospective")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
