"""Compile shared matrix partials for an ordered family of activation digits.

A reply selects one or two stored native results. Every channel solves
its own tree constraints, but the reply reads the same registers for all
channels. Indices of channels, replies and registers start at zero.
"""

from dataclasses import dataclass
from functools import cache
from typing import TypeAlias

Edge: TypeAlias = tuple[int, ...]  # One endpoint means a spoke to the center.
Tree: TypeAlias = frozenset[int]  # Indices into the list of edges.


@dataclass(frozen=True)
class Fan:
    edges: tuple[Edge, ...]
    trees: tuple[Tree, ...]

    def complement(self, width: int) -> "Fan":
        """Map spokes to path boundaries and links to the gaps between spokes."""
        spokes = sorted((edge[0], i) for i, edge in enumerate(self.edges) if len(edge) == 1)
        if len(spokes) != width + 1:
            raise ValueError("unexpected number of spokes")
        correspondence = {spokes[0][1]: (0,), spokes[-1][1]: (width - 1,)}
        for j, (_, index) in enumerate(spokes[1:-1], start=1):
            correspondence[index] = (j - 1, j)

        gaps = {}
        for j, ((left, _), (right, _)) in enumerate(zip(spokes, spokes[1:])):
            for i in range(left, right):
                gaps[i] = j
        for index, edge in enumerate(self.edges):
            if len(edge) == 2:
                correspondence[index] = (gaps[edge[0]],)

        all_edges = frozenset(range(len(self.edges)))
        return Fan(
            tuple(correspondence[i] for i in range(len(self.edges))),
            tuple(all_edges - tree for tree in self.trees),
        )


def cover(n: int, width: int, channels: int, demand: int) -> Fan:
    """Construct a lower cover, or an upper cover when n*demand exceeds capacity."""
    if n == width:
        path = ((0,),) + tuple((i - 1, i) for i in range(1, width))
        return Fan(path, (frozenset(range(n)),) * channels)
    if n < 2 * width:
        dual = cover(n, n - width, channels, channels - demand)
        return dual.complement(width)

    smaller = cover(n - width, width, channels - demand, demand)
    stars = tuple((i,) for i in range(width))
    tree = frozenset(range(n - width, n))
    return Fan(smaller.edges + stars, smaller.trees + (tree,) * demand)


def needed(count: int, channels: int, demand: int) -> int:
    return (count * demand + channels - 1) // channels


def groups(replies: int, channels: int, demand: int, budget: int) -> tuple[int, ...]:
    """Minimize total reads, breaking ties by issue count and then group sizes."""
    if not 1 <= demand <= channels or replies < 1:
        raise ValueError("invalid projection dimensions")
    if budget < needed(replies, channels, demand):
        raise ValueError("insufficient issue budget")

    @cache
    def best(count: int, left: int) -> tuple[int, int, tuple[int, ...]]:
        if not count:
            return 0, 0, ()
        choices = []
        for size in range(1, count + 1):
            width = needed(size, channels, demand)
            if width + needed(count - size, channels, demand) > left:
                continue
            reads, issues, rest = best(count - size, left - width)
            choices.append((reads + size + width - 1, issues + width, (size,) + rest))
        return min(choices)

    return best(replies, budget)[2]


@dataclass(frozen=True)
class Plan:
    issue_count: int
    reads: tuple[Edge, ...]
    trees: tuple[Tree, ...]

    def operands(self, channel: int, digits: tuple[int, ...]) -> tuple[int, ...]:
        """Solve from each tree's spokes. A link prescribes the sum of its endpoints."""
        if len(digits) != len(self.reads):
            raise ValueError("wrong number of candidate digits")
        values = {}
        pending = set(self.trees[channel])
        while pending:
            for reply in sorted(pending):
                edge = self.reads[reply]
                unknown = [i for i in edge if i not in values]
                if len(unknown) == 1:
                    reg = unknown[0]
                    values[reg] = digits[reply] - sum(values[i] for i in edge if i != reg)
                    pending.remove(reply)
                    break
            else:
                raise ValueError("dependent or disconnected tree")
        return tuple(values[i] for i in range(self.issue_count))


def compile_plan(replies: int, channels: int, demand: int, budget: int) -> Plan:
    """Lay out one contiguous register range per component, in digit order."""
    reads = []
    trees = [set() for _ in range(channels)]
    offset = 0
    for size in groups(replies, channels, demand, budget):
        width = needed(size, channels, demand)
        fan = cover(size, width, channels, demand)
        for index in sorted(range(size), key=fan.edges.__getitem__):
            for channel, tree in enumerate(fan.trees):
                if index in tree:
                    trees[channel].add(len(reads))
            reads.append(tuple(offset + i for i in fan.edges[index]))
        offset += width
    return Plan(offset, tuple(reads), tuple(map(frozenset, trees)))
