"""Check primal and dual witnesses on archived PBQP text with the standard library."""

import hashlib
import itertools
import json
import math
from pathlib import Path
import sys
import tarfile
import tempfile

from pbqp_trace import Graph


def check(graph, original, cert, result):
    # The ordering is vertex-major, including option zero (spill).
    assert graph.verify(original) < 10**6
    assert all(c >= 0 for row in graph.costs for c in row)
    options = [(i, a) for i, row in enumerate(graph.costs)
               for a, cost in enumerate(row) if cost <= 10**6]
    assert len(options) == cert["n"]
    adjusted = {(i, a): round(graph.costs[i][a]*10**6) for i, a in options}
    edges = {}
    for i, j, matrix in graph.edges:
        assert all(x in (0, math.inf) for row in matrix for x in row)
        edges[i, j] = matrix
        edges[j, i] = tuple(zip(*matrix))

    def cost(plan):
        graph.verify(plan)
        return sum(adjusted[i, a] for i, a in enumerate(plan))

    assert cost(original) == cert["baseline"]
    assert cost(result["primal"]) == cert["bound"]
    for row in result["cases"].values():
        plan = original.copy()
        for edit in row["edits"]:
            old = cost(plan)
            for i, choice in edit:
                plan[i] = choice
            assert cost(plan) < old
        assert plan == row["final"] and cost(plan) == row["score"] >= cert["bound"]

    lower = 0
    for indices, price in cert["prices"]:
        assert type(price) is int and price > 0
        assert all(type(j) is int and 0 <= j < len(options) for j in indices)
        clique = [options[j] for j in indices]
        for (i, a), (j, b) in itertools.combinations(clique, 2):
            assert edges[i, j][a][b] == math.inf
        for key in clique:
            adjusted[key] += price
        lower -= price
    for i, row in enumerate(graph.costs):
        lower += min(adjusted[i, a] for a, x in enumerate(row) if x <= 10**6)
    assert lower == cert["bound"] <= cert["baseline"]


def main(root):
    if not __debug__:
        raise RuntimeError("run the verifier with Python assertions enabled")
    original = json.loads((root / "registers.json").read_text())["kernels"]
    native = {g["hash"]: g["before"] for record in original.values()
              for g in record["pbqp"]["graphs"]}
    bounds = json.loads((root / "bounds.json").read_text())
    moves = json.loads((root / "recolor.json").read_text())
    assert bounds.keys() == moves.keys()
    total = len(bounds)
    exact = {name: 0 for name in ("native", "star", "chain", "combined")}
    with tempfile.TemporaryDirectory() as work, tarfile.open(root / "instances.tar.xz") as archive:
        path = Path(work) / "instance.txt"
        for member in archive:
            cert = bounds.pop(member.name)
            record = moves[member.name]
            assert member.isfile()
            raw = archive.extractfile(member).read()
            digest = hashlib.sha256(raw).hexdigest()
            assert digest == cert["hash"]
            path.write_bytes(raw)
            check(Graph.read(path), native[digest], cert, record)
            exact["native"] += cert["baseline"] == cert["bound"]
            for name, row in record["cases"].items():
                exact[name] += row["score"] == cert["bound"]
    assert not bounds and total == 20
    print(f"Verified {total} primal-dual certificates. Exact solutions by method: {exact}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
