"""Read all PBQP costs and check option indices against original, unreduced graphs."""

from dataclasses import dataclass
import hashlib
import math
import re


NODE = re.compile(r"(\d+) \(([^:]+):[^\)]+\): (.*)")
EDGE = re.compile(r"(\d+) \(.*?\) (\d+) rows / (\d+) \(.*?\) (\d+) cols:")


def vector(line):
    line = line.strip()
    if not (line.startswith("[") and line.endswith("]")):
        raise ValueError(f"expected a bracketed row, got {line!r}")
    result = tuple(map(float, line[1:-1].split(",")))
    if any(math.isnan(x) or x == -math.inf for x in result):
        raise ValueError("invalid cost")
    return result


@dataclass
class Graph:
    costs: list
    classes: list
    edges: list

    @classmethod
    def read(cls, path):
        costs, classes, edges = [], [], []
        lines = iter(path.read_text().splitlines())
        for line in lines:
            if not line.strip():
                continue
            if m := NODE.fullmatch(line.strip()):
                assert int(m[1]) == len(costs)
                costs.append(vector(m[3]))
                classes.append(m[2])
            elif m := EDGE.fullmatch(line.strip()):
                i, ni, j, nj = map(int, m.groups())
                assert i != j and len(costs[i]) == ni and len(costs[j]) == nj
                table = tuple(vector(next(lines)) for _ in range(ni))
                assert all(len(row) == nj for row in table)
                edges.append((i, j, table))
            else:
                raise ValueError(f"unrecognized graph input: {line!r}")
        assert len(edges) == len({tuple(sorted((i, j))) for i, j, _ in edges})
        return cls(costs, classes, edges)

    def verify(self, choices):
        assert len(choices) == len(self.costs)
        assert all(0 <= v < len(row) for row, v in zip(self.costs, choices))
        node = math.fsum(row[v] for row, v in zip(self.costs, choices))
        pair = math.fsum(m[choices[i]][choices[j]] for i, j, m in self.edges)
        assert math.isfinite(node + pair)
        return node + pair

    def structural_counts(self):
        n = len(self.costs)
        adj = [set() for _ in range(n)]
        for i, j, _ in self.edges:
            adj[i].add(j)
            adj[j].add(i)
        initial = [sum(min(3, len(v)) == i for v in adj) for i in range(4)]
        # These are elimination opportunities under a specified structural
        # policy, independent of the order selected by a native solver.
        left = set(range(n))
        eligible = [0, 0, 0]
        while left:
            i = min(left, key=lambda x: (len(adj[x]), x))
            degree = len(adj[i])
            if degree > 2:
                break
            eligible[degree] += 1
            left.remove(i)
            for j in adj[i]:
                adj[j].discard(i)
                adj[j].update(adj[i] - {j})
        unique = {m for _, _, m in self.edges}
        cells = sum(len(m)*len(m[0]) for _, _, m in self.edges)
        pooled = sum(len(m)*len(m[0]) for m in unique)
        return dict(n=n, edges=len(self.edges), initial=initial, peel=eligible, core=len(left),
                    matrices=len(unique), cells=cells, pooled=pooled,
                    hard=all(x in (0, math.inf) for m in unique for row in m for x in row))

    def block_counts(self, plan):
        blockers = [[0] * len(row) for row in self.costs]
        for i, j, table in self.edges:
            for a, row in enumerate(table):
                if math.isinf(row[plan[j]]):
                    blockers[i][a] += 1
            for b, value in enumerate(table[plan[i]]):
                if math.isinf(value):
                    blockers[j][b] += 1

        def histogram(spilled):
            data = [v for i, row in enumerate(blockers) if (plan[i] == 0) == spilled
                    for a, v in enumerate(row) if a and a != plan[i] and math.isfinite(self.costs[i][a])]
            return [sum(min(v, 3) == k for v in data) for k in range(4)]

        return dict(spilled=histogram(True), allocated=histogram(False))


def inspect(path, trace, *, allow_exchanges=False):
    left, assignments = trace.split(" before")
    before, after = [list(map(int, x.split())) for x in assignments.split(" after")]
    names = ("round", "snapshot_ns", "solve_ns", "repair_ns", "supported",
             "pointers", "tried", "accepted", "moved")
    result = dict(zip(names, map(int, left.split()[1:]), strict=True))
    g = Graph.read(path)
    c0, c1 = g.verify(before), g.verify(after)
    assert c1 <= c0 + 1e-6*max(1.0, abs(c0))
    if allow_exchanges:
        assert 0 <= before.count(0) - after.count(0) <= result["accepted"]
        assert sum(x != y for x, y in zip(before, after)) <= result["moved"]
        assert (before == after) == (result["accepted"] == 0)
    else:
        assert before.count(0) - after.count(0) == result["accepted"]
        assert all(x == 0 or y != 0 for x, y in zip(before, after))
    features = g.structural_counts()
    assert features["hard"] and result["supported"]
    return dict(**result, **features, hash=hashlib.sha256(path.read_bytes()).hexdigest(),
                before=before, after=after, original=c0, repaired=c1, blockers=g.block_counts(before))
