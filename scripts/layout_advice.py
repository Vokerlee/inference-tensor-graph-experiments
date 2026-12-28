"""Minimum one-shot advice for exact causal dispatch with two layouts.

A producer with the entire request word sends one index. The consumer sees
the current request before each decision. Both use the same price table.
Equal-cost predecessor edges must be preserved while compiling the policy.
"""

from dataclasses import dataclass
from math import inf


@dataclass(frozen=True)
class Need:
    left: int
    right: int
    total: int


def demand(items):
    """Cover both child minima and its total, for every possible next symbol."""
    forced = [0, 0]
    total = 0
    for parents, child in items:
        total = max(total, child.total)
        for mask, count in zip((*parents, parents[0] | parents[1]),
                               (child.left, child.right, child.total)):
            assert mask or count == 0
            if mask in (1, 2):
                forced[mask-1] = max(forced[mask-1], count)
    return Need(*forced, max(total, sum(forced)))


def divide(pool, parents, child):
    """Return a two-by-two allocation. Excess labels may be dropped."""
    count = child.total
    room = [sum(x for p, x in enumerate(pool) if m & (1 << p)) for m in parents]
    a = max(child.left, count-room[1])
    target = (a, count-a)
    assert a <= room[0] and target[1] >= child.right
    spare = list(pool)
    flow = [[0, 0], [0, 0]]
    # Allocate forced destinations first. Then either parent can fill the rest.
    for f in sorted(range(2), key=lambda x: parents[x].bit_count()):
        pending = target[f]
        for p in (0, 1):
            if parents[f] & (1 << p):
                given = min(spare[p], pending)
                flow[p][f] = given
                spare[p] -= given
                pending -= given
        assert pending == 0
    return target, tuple(map(tuple, flow))


def edges(layer, u, symbol):
    cost = [inf, inf]
    parents = [0, 0]
    kernels = {}
    for p in (0, 1):
        if u[p] == inf:
            continue
        for c, f, k in layer[p][symbol]:
            v = u[p] + c
            if v < cost[f]:
                cost[f], parents[f] = v, 0
            if v == cost[f]:
                parents[f] |= 1 << p
                kernels[p, f] = k
    best = min(cost)
    return tuple(c-best for c in cost), tuple(parents), kernels


class Advice:
    def __init__(self, game):
        layers, end, self.start = game
        self.root = tuple(0 if p == self.start else inf for p in (0, 1))
        self.steps = []
        states = {self.root}
        for layer in layers:
            table = {u: [edges(layer, u, m) for m in range(len(layer[0]))] for u in states}
            self.steps.append(table)
            states = {v for row in table.values() for v, _, _ in row}
        self.needs = [{} for _ in range(len(layers)+1)]
        for u in states:
            first, second = (x+y for x, y in zip(u, end))
            self.needs[-1][u] = Need(int(first < second), int(second < first), 1)
        for i in reversed(range(len(layers))):
            for u, row in self.steps[i].items():
                self.needs[i][u] = demand((parents, self.needs[i+1][v])
                                          for v, parents, _ in row)
        self.count = self.needs[0][self.root].total
        self.pool = tuple(self.count if p == self.start else 0 for p in (0, 1))

    def advance(self, i, u, pool, symbol):
        v, parents, kernels = self.steps[i][u][symbol]
        target, flow = divide(pool, parents, self.needs[i+1][v])
        return v, target, flow, kernels

    def encode(self, word):
        """Trace the one surviving rank back to the initial message."""
        assert len(word) == len(self.steps)
        u, pool = self.root, self.pool
        history = []
        for i, m in enumerate(word):
            u, pool, flow, _ = self.advance(i, u, pool, m)
            history.append(flow)
        f, rank = pool.index(1), 0
        for flow in reversed(history):
            p = int(rank >= flow[0][f])
            rank += (flow[p][0] if f else 0) - (flow[0][f] if p else 0)
            f = p
        assert f == self.start and 0 <= rank < self.count
        return rank

    def route(self, symbols, message):
        """Yield one physical kernel per arriving symbol, never reading ahead."""
        u, pool, p, rank = self.root, self.pool, self.start, message
        for i, m in enumerate(symbols):
            u, pool, flow, kernels = self.advance(i, u, pool, m)
            if rank < 0 or rank >= sum(flow[p]):
                raise ValueError("message not valid for this word")
            f = int(rank >= flow[p][0])
            rank += (flow[0][f] if p else 0) - (flow[p][0] if f else 0)
            yield kernels[p, f], f
            p = f

    def witnesses(self):
        """Construct a minimum-message lower certificate of pairwise conflicts."""
        def visit(i, u, prefix, side):
            need = self.needs[i][u]
            if i == len(self.steps):
                yield prefix
                return
            if side is None and need.total == need.left + need.right:
                for p, n in enumerate((need.left, need.right)):
                    if n:
                        yield from visit(i, u, prefix, p)
                return
            for m, (v, parents, _) in enumerate(self.steps[i][u]):
                child = self.needs[i+1][v]
                if side is None:
                    if child.total == need.total:
                        yield from visit(i+1, v, prefix+(m,), None)
                        return
                else:
                    n = (need.left, need.right)[side]
                    for f, mask, size in ((None, parents[0] | parents[1], child.total),
                                          (0, parents[0], child.left), (1, parents[1], child.right)):
                        if mask == 1 << side and size == n:
                            yield from visit(i+1, v, prefix+(m,), f)
                            return
            raise AssertionError("unexplained lower bound")

        return list(visit(0, self.root, (), None))
