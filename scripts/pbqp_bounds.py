"""Certify lower bounds for the hard-conflict costs in an LLVM text dump."""

import hashlib
import json
import math
from pathlib import Path
import time

import networkx as nx
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_array

from pbqp_trace import Graph


SCALE = 10**6


def incidence(rows, width):
    r, c = zip(*((i, j) for i, row in enumerate(rows) for j in row))
    return coo_array((np.ones(len(r)), (r, c)), shape=(len(rows), width)).tocsr()


class ConflictModel:
    """Each option belongs to one domain and at most one place per clique."""

    def __init__(self, g, incumbent):
        bound = g.verify(incumbent)
        assert all(x >= 0 for row in g.costs for x in row) and bound < 1e6
        self.options = [(i, a) for i, row in enumerate(g.costs)
                        for a, value in enumerate(row) if value <= 1e6]
        self.index = {option: j for j, option in enumerate(self.options)}
        self.domains = [[] for _ in g.costs]
        self.costs = []
        for j, (i, a) in enumerate(self.options):
            self.domains[i].append(j)
            self.costs.append(round(g.costs[i][a]*SCALE))
        self.base = self.score(incumbent)
        assert self.base < 10**6*SCALE and all(self.domains)
        self.conflicts = nx.Graph()
        for i, j, table in g.edges:
            for a, row in enumerate(table):
                for b, value in enumerate(row):
                    assert value == 0 or value == math.inf
                    if value and (i, a) in self.index and (j, b) in self.index:
                        self.conflicts.add_edge(self.index[i, a], self.index[j, b])

    def score(self, plan):
        return sum(self.costs[self.index[i, a]] for i, a in enumerate(plan))

    def verify_dual(self, prices):
        # Integer arithmetic only. Even a partial or non-optimal dual is valid.
        adjusted = self.costs.copy()
        value = 0
        for clique, price in prices:
            assert isinstance(price, int) and price > 0
            assert len(set(clique)) == len(clique)
            assert all(self.conflicts.has_edge(i, j)
                       for k, i in enumerate(clique) for j in clique[:k])
            value -= price
            for i in clique:
                adjusted[i] += price
        for domain in self.domains:
            value += min(adjusted[i] for i in domain)
        assert value <= self.base
        return value

    def relax(self, groups):
        if not groups:
            return self.verify_dual([]), [], None
        width = len(self.costs)
        model = linprog(np.array(self.costs, dtype=float)/SCALE,
                        A_ub=incidence(groups, width), b_ub=np.ones(len(groups)),
                        A_eq=incidence(self.domains, width), b_eq=np.ones(len(self.domains)),
                        method="highs-ds", options={"time_limit": 12.0})
        if not model.success:
            return self.verify_dual([]), [], None
        prices = [[list(group), int(round(-price*SCALE))]
                  for group, price in zip(groups, model.ineqlin.marginals, strict=True)
                  if -price*SCALE >= 0.51]
        return self.verify_dual(prices), prices, model.x

    def analyze(self, graph):
        groups = []
        for clique in nx.find_cliques(self.conflicts):
            if len(groups) >= 50000:
                raise RuntimeError("excessive clique count")
            groups.append(sorted(clique))
        groups.sort()
        weak, _, _ = self.relax(sorted(self.conflicts.edges))
        strong, prices, fractional = self.relax(groups)
        plan = None
        if fractional is not None and np.max(np.abs(fractional - np.rint(fractional))) < 1e-6:
            plan = [self.options[max(domain, key=fractional.__getitem__)][1]
                    for domain in self.domains]
            graph.verify(plan)
            assert self.score(plan) >= strong
        return dict(n=len(self.options), conflicts=self.conflicts.number_of_edges(),
                    groups=len(groups), baseline=self.base, bound=strong, edge_bound=weak,
                    primal=plan, score=self.score(plan) if plan is not None else None,
                    prices=prices)


def main():
    records = json.loads(Path("out/registers.json").read_text())["kernels"]
    results = {}
    for name, record in records.items():
        folder = Path("work", Path(name).stem, "pbqp")
        for r in record["pbqp"]["graphs"]:
            path, = folder.glob(f"*.{r['round']}.pbqpgraph")
            assert hashlib.sha256(path.read_bytes()).hexdigest() == r["hash"] and r["hard"]
            graph = Graph.read(path)
            begin = time.perf_counter_ns()
            problem = ConflictModel(graph, r["before"])
            row = problem.analyze(graph)
            row.update(elapsed_ns=time.perf_counter_ns()-begin, hash=r["hash"])
            results[path.name] = row
    Path("out/bounds.json").write_text(json.dumps(results) + "\n")


if __name__ == "__main__":
    main()
