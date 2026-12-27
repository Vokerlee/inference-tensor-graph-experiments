"""Cross-clique register exchanges and independent witnesses for the dual bound."""

from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

import networkx as nx
import numpy as np
from scipy.optimize import LinearConstraint, milp

from pbqp_bounds import ConflictModel, incidence
from pbqp_matching import Boundary
from pbqp_trace import Graph


def attain(problem, before, bound, prices):
    """Minimum-edit solution on the dual equality face, if attainable."""
    assert bound == problem.verify_dual(prices)
    if problem.base == bound:
        return "native", before
    adjusted = problem.costs.copy()
    for clique, price in prices:
        for i in clique:
            adjusted[i] += price
    width = len(adjusted)
    allowed = np.zeros(width)
    for domain in problem.domains:
        m = min(adjusted[i] for i in domain)
        for i in domain:
            allowed[i] = int(adjusted[i] == m)
    groups = sorted(sorted(c) for c in nx.find_cliques(problem.conflicts))
    required = problem.domains + [g for g, _ in prices]
    conditions = [LinearConstraint(incidence(groups, width), 0, 1),
                  LinearConstraint(incidence(required, width), 1, 1)]
    edits = np.array([a != before[i] for i, a in problem.options], dtype=float)
    result = milp(edits, integrality=1, constraints=conditions,
                  bounds=(np.zeros(width), allowed), options={"time_limit": 12.0})
    if result.x is None:
        return result.message, None
    plan = [problem.options[max(domain, key=result.x.__getitem__)][1]
            for domain in problem.domains]
    assert problem.score(plan) == bound
    return result.message, plan


class Recolor(Boundary):
    def alternating(self, plan, i, a):
        # If the forced choice encounters a holder of that register, try
        # giving the holder the register that the current value released.
        edit = {i: a}
        todo = [i]
        while todo:
            u = todo.pop()
            for v, matrix in self.arcs[u].items():
                if matrix[edit[u]][edit.get(v, plan[v])] == 0:
                    continue
                if v in edit:
                    return None
                options = [b for b, value in enumerate(matrix[plan[u]])
                           if value and b and self.graph.costs[v][b] < 1e6]
                if len(options) != 1:
                    return None
                edit[v], = options
                todo.append(v)
        return edit

    def chains(self, plan):
        for i, a in enumerate(plan):
            if a:
                for choice in range(1, len(self.graph.costs[i])):
                    if self.graph.costs[i][choice] < self.graph.costs[i][a]:
                        if edit := self.alternating(plan, i, choice):
                            yield edit

    def stars(self, plan):
        # One new spill can unlock several non-overlapping live intervals.
        offers = defaultdict(list)
        for i, orig in enumerate(plan):
            if orig:
                continue
            for a in range(1, len(self.graph.costs[i])):
                if self.graph.costs[i][a] >= 1e6:
                    continue
                conflicts = [j for j, edge in self.arcs[i].items() if edge[a][plan[j]]]
                if len(conflicts) == 1 and self.graph.costs[conflicts[0]][0] < 1e6:
                    offers[conflicts[0]].append((i, a))
        for holder, options in offers.items():
            for ix, (i, a) in enumerate(options):
                yield {holder: 0, i: a}
                for j, b in options[:ix]:
                    if i != j and (j not in self.arcs[i] or self.arcs[i][j][a][b] == 0):
                        yield {holder: 0, i: a, j: b}

    def improve(self, plan, modes):
        def step(current):
            best, gain = current, 1e-6
            for mode in modes:
                for edit in mode(current):
                    saving = math.fsum(self.graph.costs[i][current[i]]-self.graph.costs[i][v]
                                       for i, v in edit.items())
                    if saving > gain:
                        best, gain = current.copy(), saving
                        for i, a in edit.items():
                            best[i] = a
            self.graph.verify(best)
            return best
        return self.optimize(plan, step)


def main():
    records = json.loads(Path("out/registers.json").read_text())["kernels"]
    bounds = json.loads(Path("out/bounds.json").read_text())
    output = {}
    for name, record in records.items():
        folder = Path("work", Path(name).stem, "pbqp")
        for r in record["pbqp"]["graphs"]:
            path, = folder.glob(f"*.{r['round']}.pbqpgraph")
            row = bounds[path.name]
            assert hashlib.sha256(path.read_bytes()).hexdigest() == row["hash"] == r["hash"]
            g = Graph.read(path)
            before = r["before"]
            problem = ConflictModel(g, before)
            status, plan = attain(problem, before, row["bound"], row["prices"])
            if plan is not None:
                g.verify(plan)
            moves = Recolor(g)
            tests = {"chain": [moves.chains], "star": [moves.stars],
                     "combined": [moves.chains, moves.stars]}
            cases = {}
            for key, modes in tests.items():
                solution = moves.improve(before, modes)
                score = problem.score(solution["final"])
                assert score >= row["bound"]
                cases[key] = dict(**solution, score=score)
            output[path.name] = dict(status=status, primal=plan, cases=cases)
    Path("out/recolor.json").write_text(json.dumps(output) + "\n")


if __name__ == "__main__":
    main()
