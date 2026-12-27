"""Identify and solve register-assignment subgraphs of captured LLVM PBQP instances."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from pbqp_trace import Graph


class Boundary:
    def __init__(self, graph):
        self.graph = graph
        self.arcs = [{} for _ in graph.costs]
        for i, j, table in graph.edges:
            self.arcs[i][j] = table
            self.arcs[j][i] = tuple(zip(*table))

    def cliques(self):
        # Greedy, deterministic coverage. Check each resulting clique separately.
        result = set()
        for i, adj in enumerate(self.arcs):
            group = {i}
            for j in sorted(adj, key=lambda a: (-len(self.arcs[a]), a)):
                if group <= self.arcs[j].keys():
                    group.add(j)
            result.add(tuple(sorted(group)))
        return sorted(result)

    def partition(self, group):
        # Within a clique, do the original conflicts mean equality of a
        # resource label? A transitive closure is safe only after validation.
        parent = {}

        def find(x):
            if x not in parent:
                parent[x] = x
            if parent[x] != x:
                parent[x] = find(parent[x])
            return parent[x]

        for p, i in enumerate(group):
            for j in group[:p]:
                for a, row in enumerate(self.arcs[i][j]):
                    for b, value in enumerate(row):
                        if math.isinf(value):
                            parent[find((i, a))] = find((j, b))
        labels = {i: [find((i, a)) for a in range(len(self.graph.costs[i]))] for i in group}
        for p, i in enumerate(group):
            for j in group[:p]:
                for a, row in enumerate(self.arcs[i][j]):
                    for b, value in enumerate(row):
                        if (labels[i][a] == labels[j][b]) != math.isinf(value):
                            return None
        return labels

    def assign(self, group, labels, plan):
        index = {x: j for j, x in enumerate(sorted(set().union(*labels.values())))}
        matrix = np.full((len(group), len(index)), math.inf)
        option = {}
        for r, i in enumerate(group):
            for a, cost in enumerate(self.graph.costs[i]):
                if not math.isfinite(cost) or cost >= 1e30:
                    continue
                col = index[labels[i][a]]
                if matrix[r, col] <= cost:
                    continue
                if any(math.isinf(edge[a][plan[j]]) for j, edge in self.arcs[i].items()
                       if j not in labels):
                    continue
                matrix[r, col] = cost
                option[r, col] = a
        rows, cols = linear_sum_assignment(matrix)
        assert len(rows) == len(group)
        updated = plan.copy()
        for r, col in zip(rows, cols):
            updated[group[r]] = option[r, col]
        self.graph.verify(updated)
        return updated

    def one_swap(self, plan):
        best = plan
        score = self.graph.verify(best)
        for i, orig in enumerate(plan):
            if orig:
                continue
            for a in range(1, len(self.graph.costs[i])):
                if not math.isfinite(self.graph.costs[i][a]):
                    continue
                conflicts = [j for j, edge in self.arcs[i].items() if math.isinf(edge[a][plan[j]])]
                if len(conflicts) != 1:
                    continue
                j = conflicts[0]
                if self.graph.costs[j][0] >= 1e30:
                    continue
                changed = plan.copy()
                changed[i], changed[j] = a, 0
                candidate = self.graph.verify(changed)
                if candidate + 1e-6 < score:
                    best, score = changed, candidate
        return best

    def optimize(self, plan, step):
        reference = self.graph.verify(plan)
        trace = []
        while True:
            new = step(plan)
            if self.graph.verify(new) + 1e-6 >= self.graph.verify(plan):
                break
            trace.append([(i, y) for i, (x, y) in enumerate(zip(plan, new)) if x != y])
            plan = new
        return dict(gain=reference-self.graph.verify(plan), edits=trace, final=plan,
                    spills=plan.count(0))

    def probe(self, plan):
        before = self.graph.verify(plan)
        cliques = self.cliques()
        regions = [(g, labels) for g in cliques if (labels := self.partition(g)) is not None]

        def best(current):
            options = (self.assign(g, labels, current) for g, labels in regions)
            return min(options, key=self.graph.verify, default=current)

        return dict(cliques=len(cliques), reducible=len(regions), base=before,
                    max_size=max((len(g) for g, _ in regions), default=0),
                    assignment=self.optimize(plan, best), swap=self.optimize(plan, self.one_swap))


def main():
    records = json.loads(Path("out/registers.json").read_text())["kernels"]
    results = {}
    for name, record in records.items():
        folder = Path("work", Path(name).stem, "pbqp")
        for r in record["pbqp"]["graphs"]:
            path, = folder.glob(f"*.{r['round']}.pbqpgraph")
            assert hashlib.sha256(path.read_bytes()).hexdigest() == r["hash"] and r["hard"]
            graph = Graph.read(path)
            results[path.name] = Boundary(graph).probe(r["before"])
    Path("out/assignment.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
