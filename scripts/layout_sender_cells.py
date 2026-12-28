"""Exact cell criterion for a sender with at most h future requests.

The reference implementation enumerates partitions. It is intended for
small problems, independently of the constructive packing algorithm.
"""

from functools import cache
from itertools import product

from layout_advice import Advice


@cache
def partitions(size):
    """Restricted growth strings, one per partition of an ordered set."""
    if size == 1:
        return ((0,),)
    return tuple(prefix+(v,) for prefix in partitions(size-1)
                 for v in range(max(prefix)+2))


def assignments(parent, child, predecessors, projection):
    """Count packet values consumed in each parent cell, or reject."""
    labels, layouts = parent
    groups, exits = child
    origins = {}
    for j, cell in enumerate(groups):
        k = labels[projection[j]]
        if origins.setdefault(cell, k) != k:
            return None
        if not predecessors[exits[cell]] & (1 << layouts[k]):
            return None
    return tuple(sum(v == i for v in origins.values()) for i in range(len(layouts)))


def valid(game, widths, h):
    """Bottom-up test on normalized forward costs. Preserve all tied exits."""
    base = Advice(game)
    n = len(widths)
    assert h >= 0 and n == len(base.steps)
    sizes = [len(next(iter(row.values()))) for row in base.steps]

    def domain(i):
        return list(product(*(range(k) for k in sizes[i:i+h])))

    below = {}
    for u in base.needs[-1]:
        costs = [a+b for a, b in zip(u, game[1])]
        below[u] = [((0,), (p,)) for p, value in enumerate(costs) if value == min(costs)]
    for i in reversed(range(n)):
        children = domain(i+1)
        contexts = domain(i)
        projection = [[contexts.index(((m,)+s)[:h]) for s in children]
                      for m in range(sizes[i])]
        current = {}
        for u, row in base.steps[i].items():
            candidates = ([((0,)*len(contexts), (base.start,))] if not i else
                          [(partition, labels) for partition in partitions(len(contexts))
                           for labels in product(range(2), repeat=max(partition)+1)])
            current[u] = []
            for cells in candidates:
                demand = {(0,)*len(cells[1])}
                for m, (v, pred, _) in enumerate(row):
                    uses = {assignments(cells, config, pred, projection[m])
                            for config in below[v]} - {None}
                    costs = (tuple(x+y for x, y in zip(a, b, strict=True))
                             for a in demand for b in uses)
                    demand = {c for c in costs if max(c) <= 1 << widths[i]}
                    if not demand:
                        break
                if demand:
                    current[u].append(cells)
        below = current
    return bool(below[base.root])
