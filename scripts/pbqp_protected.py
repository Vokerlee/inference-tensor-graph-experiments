"""Price a strict no-regression constraint for a static PBQP race.

Use only the original 4,224 photo-derived matrices. Each uncovered graph
chooses a proof order. Milestones assigned to one order share all work
up to the shorter milestone, even when the deadlines differ.
"""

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
    for p in (5, 6, 8):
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


if __name__ == "__main__":
    verify()
