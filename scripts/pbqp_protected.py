"""Price a strict no-regression constraint for a static PBQP race.

Use only the original 4,224 photo-derived matrices. Each uncovered graph
chooses a proof order. Milestones assigned to one order share all work
up to the shorter milestone, even when the deadlines differ.
"""

from fractions import Fraction
import json
from pathlib import Path
import sys
from itertools import combinations, product

from pbqp_schedule_transfer import dedicated
from pbqp_tape_check import load


def cut_load(assignments, time):
    demand = {}
    for j, work, deadline in assignments:
        forced = max(0, work - max(0, deadline - time))
        demand[j] = max(demand.get(j, 0), forced)
    return sum(demand.values())


def capacity(assignments):
    """Minimum worker count once each graph's winning order is fixed."""
    assert all(1 <= w <= d for _, w, d in assignments)
    deadlines = {d for _, _, d in assignments}
    return max(((cut_load(assignments, t) + t - 1) // t for t in deadlines), default=0)


def assign(tasks, workers):
    """Return one assignment or exhaust the complete search tree."""
    tasks = sorted(tasks, key=lambda group: (len(group), group[0][2], group))
    active = []

    def search():
        if len(active) == len(tasks):
            return tuple(active)
        for option in tasks[len(active)]:
            active.append(option)
            if capacity(active) <= workers:
                result = search()
                if result is not None:
                    return result
            active.pop()
        return None

    return search()


def tiny_check():
    """Enumerate all service sequences independently of flow or cut arithmetic."""
    # Three orders with one or more prefix demands. Same-order demands
    # at different deadlines must share work. Include empty obligations.
    menus = []
    for order in range(3):
        jobs = [(order, w, d) for d in range(1, 4) for w in range(1, d + 1)]
        menus.append([s for n in range(3) for s in combinations(jobs, n)])
    minimum = {}
    for workers in range(4):
        for tape in product(tuple(combinations(range(3), workers)), repeat=3):
            limits = tuple(tuple(sum(j in t for t in tape[:d]) for d in (1, 2, 3))
                           for j in range(3))
            options = [[s for s in menu if all(limits[j][d-1] >= w for j, w, d in s)]
                       for menu in menus]
            for selection in product(*options):
                minimum.setdefault(selection, workers)
    checked = 0
    for selection in product(*menus):
        assert capacity(sum(selection, ())) == minimum[selection]
        checked += 1
    print("exhaustive milestone cases", checked)


def verify():
    tiny_check()
    rows = load()
    assert len(rows) == 4224
    for p in (5, 6, 7, 8):
        fixed, misses = dedicated(list(rows.values()), p-1)
        tasks = {}
        for graph, (counts, volume) in rows.items():
            deadline = 2 * min(counts)
            if min([volume] + [counts[j] for j in fixed]) > deadline:
                tasks[graph] = tuple((j, w, deadline) for j, w in enumerate(counts)
                                     if w <= deadline)
        assert len(tasks) == misses
        for extra in range(len(tasks)+1):
            choices = assign(tasks.values(), extra)
            if choices is not None:
                break
        print("static", p, fixed, "misses", misses, "extra", extra, "total", p + extra)
        assert choices is not None and capacity(choices) == extra
        for graph, options in tasks.items():
            assert set(choices).intersection(options)
            print(graph, "deadline", options[0][2], "orders",
                  [(j, w) for j, w, _ in options])
        print("assignment", choices)
        for t in sorted({d for _, _, d in choices}):
            print("time", t, "forced", cut_load(choices, t), "available", extra*t)
        if extra > 1:
            for n in range(1, len(tasks)+1):
                witness = next((s for s in combinations(tasks, n)
                                if assign([tasks[g] for g in s], extra-1) is None), None)
                if witness:
                    print("obstruction", witness)
                    break


def finish(order, k):
    """Round of the kth expansion of one of the three backup orders."""
    if order == 15:
        return 4 * ((k - 1) // 2) + 3 + (k - 1) % 2 if k <= 18 else None
    if k <= 9:
        return 4 * (k - 1) + (1 if order == 3 else 2)
    if order == 5:
        return 38 + 3 * (k - 10)
    return 37 + 3 * ((k - 10) // 2) + 2 * ((k - 10) % 2)


def protected(rows):
    # The static sets are fixed by the lexicographic training rule.
    def run(w, v):
        base = min(v, *(w[j] for j in (0, 6, 14, 17, 20)))
        both = min(base, w[3], w[5])
        alternative = min(base, w[3], w[15])
        alternate = min(base, 2 * w[3] - 1, 2 * w[15])
        reserve = min([base] + [t for j in (3, 5, 15) if (t := finish(j, w[j]))])
        assert reserve <= base and alternate <= base
        assert alternate <= 2 * alternative and 5 * reserve <= 19 * both
        return dict(static6=base, alternating=alternate, brief=reserve,
                    static8=both, variant8=alternative)

    observed = [run(w, v) for w, v in rows]
    for name in observed[0]:
        times = [r[name] for r in observed]
        ratios = [Fraction(t, min(w)) for t, (w, _) in zip(times, rows)]
        print(name, "misses", sum(r > 2 for r in ratios), "rounds", sum(times),
              "worst", str(max(ratios)), "better than six",
              sum(r[name] < r["static6"] for r in observed))
        if len(rows) == 4224 and name != "static6":
            assert max(ratios) <= 2


def verify_protection(path):
    photos = load()
    # Lower bound for retaining the static five. Distinct orders need
    # at least 4,497 rounds. Order 6 is the only possible shared proof.
    def eligible(i):
        w, v = photos[f"taef1/{i}"]
        d = 2 * min(w)
        assert min(v, *(w[j] for j in (0, 14, 17, 20))) > d
        return {j: t for j, t in enumerate(w) if t <= d}, d

    (a, da), (b, db), (c, dc) = map(eligible, (808, 1375, 1646))
    assert max(da, db, dc) == 3476 and a == {3: 1466}
    assert 3 not in b and 3 not in c and b.keys() & c.keys() == {6}
    assert sum(min(s.values()) for s in (a, b, c)) == 4497
    assert a[3] + max(b[6], c[6]) == 4896
    # A factor strictly below 38/10 relative to the original static
    # eight would require ten units each on 3 and 5 by round 37.
    options, d = eligible(105)
    assert d == 36 and options == {5: 35, 15: 18, 22: 31}
    assert min(10 + max(10, options[5]), 20 + options[15], 20 + options[22]) > 37
    seen = {3: 0, 5: 0, 15: 0}
    for t, j in enumerate([3, 5, 15, 15] * 9 + [3, 5, 3] * 32, 1):
        seen[j] += 1
        assert finish(j, seen[j]) == t
    assert finish(15, 19) is None
    for j in (3, 5):
        assert all(5 * finish(j, k) <= 19 * k for k in range(1, 12))
    assert finish(5, 10) == 38
    for k in (10, 11):
        assert finish(3, k + 2) == finish(3, k) + 3
        assert finish(5, k + 1) == finish(5, k) + 3
    print("original calibration")
    protected(list(photos.values()))
    print("generated calibration, retrospective")
    data = json.loads(Path(path).read_text())
    rows = [([s[i] for s in layer["counts"]], v)
            for layer in data["current"] for i, v in enumerate(layer["volume"])]
    assert len(rows) == 2112
    protected(rows)


if __name__ == "__main__":
    verify()
    verify_protection(sys.argv[1])
