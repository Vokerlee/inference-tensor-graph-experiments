"""Separate future information from the identity of a measured price table."""

from functools import cache
from itertools import product
import json
from pathlib import Path
import random
import sys

from layout_budgets import frontier, game, intersect, offline, price
from layout_compatibility import compare
from layout_lookahead import transitions
from pbqp_kernel_plan import FORMATS, price as block_cost


def combine(name, records, kernels):
    # For shared layouts only, use the capture-specific best kernel for each
    # edge. For a common implementation keep even kernels that win neither.
    first, second = [transitions(name, row["rows"], row["final_ns"]) for row in records]
    assert first[2] == second[2] and first[4] == second[4]
    mask, options = first[3:]
    layers = []
    for i, rows in enumerate(zip(*(row["rows"] for row in records), strict=True)):
        table = [[[] for _ in row] for row in first[0][i]]
        for p in (0, 1):
            if kernels:
                for k, option in enumerate(options):
                    if name == "mobile":
                        f = FORMATS[option[2]]
                        costs = [block_cost(r, p, option) for r in rows]
                    else:
                        f = (0, 1, 0)[option[2]]
                        prev = (0, 1, 1)[option[0]]
                        costs = [r["cost"][k]+(p != prev)*r["transpose"][p] for r in rows]
                    table[p][mask(option)].append((*costs, f, k))
            for m, edges in enumerate(table[p]):
                left, right = [data[0][i][p][m] for data in (first, second)]
                if not kernels:
                    for (a, f, _), (b, g, _) in zip(left, right, strict=True):
                        assert f == g
                        edges.append((a, b, f, f))
                for j, profile in enumerate((left, right)):
                    actual = {f: min(e[j] for e in edges if e[2] == f) for _, _, f, _ in edges}
                    assert actual == {f: cost for cost, f, _ in profile}
        layers.append(table)
    return layers, tuple(zip(first[1], second[1], strict=True)), first[2]


def direct(layers, terminal, start, h):
    """Enumerate revelations, actions and both paid costs, without frontiers."""
    n = len(layers)
    alphabet = range(len(layers[0][0]))
    baseline = {}
    for word in product(alphabet, repeat=n):
        paths = [(start, 0, 0)]
        for table, token in zip(layers, word, strict=True):
            paths = [(f, x+a, y+b) for p, x, y in paths for a, b, f, _ in table[p][token]]
        values = [(x+terminal[f][0], y+terminal[f][1]) for f, x, y in paths]
        baseline[word] = tuple(map(min, zip(*values)))

    def visit(i, p, x, y, known):
        if i == n:
            a, b = baseline[known]
            return max(x+terminal[p][0]-a, y+terminal[p][1]-b)
        if len(known) < min(n, i+h+1):
            return max(visit(i, p, x, y, known+(m,)) for m in alphabet)
        return min(visit(i+1, f, x+a, y+b, known) for a, b, f, _ in layers[i][p][known[i]])

    return visit(0, start, 0, 0, ())


def restricted(args, h, words):
    """Recheck a counterexample without normalized pairs or prefix pruning."""
    layers, terminal, start = args
    costs = [offline(*args, word)[1] for word in words]

    @cache
    def worst(i, p, left, right, active):
        if i == len(layers):
            assert len(active) == 1
            a, b = costs[active[0]]
            return max(left+terminal[p][0]-a, right+terminal[p][1]-b)
        groups = {}
        for j in active:
            groups.setdefault(tuple(words[j][:i+h+1]), []).append(j)
        return max(min(worst(i+1, f, left+a, right+b, tuple(indices))
                       for a, b, f, _ in layers[i][p][prefix[i]])
                   for prefix, indices in groups.items())

    value = worst(0, start, 0, 0, tuple(range(len(words))))
    worst.cache_clear()
    return value


def verify_extension(args, proof):
    for record in proof.get("extension", []):
        if record["status"] == "conflict":
            cost = restricted(args, record["delay"], record["words"])
            assert cost > proof["lower"]
            record["subset_lower"] = cost


def forced_preview(n):
    """A single layout suffices to force a delay of n-1 under hidden prices."""
    first = [(0, 1, 0, 0), (1, 0, 0, 1)]
    middle = [(0, 0, 0, 0)]
    last = [[(0, 2, 0, 0), (1, 0, 0, 1)], [(2, 0, 0, 0), (0, 1, 0, 1)]]
    layers = [[[first]*2]*2]+[[[middle]*2]*2]*(n-2)+[[last]*2]
    return layers, [(0, 0)]*2, 0


def check():
    for n in range(2, 9):
        args = forced_preview(n)
        proof = game(*args, 0, close_gap=True)["clairvoyant"]
        assert proof["lower"] == proof["upper"] == 1
        verify_extension(args, proof)
        assert [x["status"] for x in proof["extension"]] == ["conflict"]*(n-2)+["met"]
    rng = random.Random(8804)
    for _ in range(500):
        def points():
            return frontier((rng.randrange(-5, 12), rng.randrange(-8, 15)) for _ in range(12))
        a, b = points(), points()
        brute = frontier((max(x, u), max(y, v)) for (x, y), (u, v) in product(a, b))
        assert intersect(a, b) == brute
    checks = 0
    for n in range(1, 6):
        for _ in range(35):
            def actions():
                return [(rng.randrange(9), rng.randrange(9), rng.randrange(2), k)
                        for k in range(rng.randrange(1, 4))]
            args = ([[[actions(), actions()] for _ in range(2)] for _ in range(n)],
                    [(rng.randrange(8), rng.randrange(8)) for _ in range(2)], rng.randrange(2))
            exact = direct(*args, n-1)
            for h in range(n):
                observed = game(*args, h, close_gap=True)
                match = observed["clairvoyant"]
                assert match["lower"] == match["upper"] == exact
                verify_extension(args, match)
                for record in match.get("extension", []):
                    assert (record["status"] == "met") == (direct(*args, record["delay"]) == exact)
                assert observed["value"] == direct(*args, h)
                assert price(observed["frontier"]) == observed["value"]
                if h == n-1:
                    assert observed["full_lower"] == observed["value"]
                checks += 1
    return checks


def main(folder):
    report = dict(games=check(), profiles={})
    print(report["games"], "direct comparisons", flush=True)
    for name in ("mobile", "axis"):
        for workers in (1, 2):
            stem = f"{name}-{workers}"
            pair = [json.loads((folder/f"{stem}-{j}.json").read_bytes()) for j in range(2)]
            comparison = compare(name, *pair)
            for mode in ("layout", "kernel"):
                args = combine(name, pair, mode == "kernel")
                seed = comparison[mode]["witness"]
                lower = offline(*args, seed)[0]
                assert 2*lower >= comparison[mode]["maximum_ns"]
                row = dict(full_lower=lower, witness=seed, horizons=[])
                report["profiles"][stem+"-"+mode] = row
                for h in range(4):
                    result = game(*args, h, close_gap=(h == 2))
                    if row["horizons"]:
                        assert result["value"] <= row["horizons"][-1]["value"]
                    if result["full_lower"] > row["full_lower"]:
                        row.update(full_lower=result["full_lower"], witness=result["witness"])
                    if proof := result["clairvoyant"]:
                        if proof["lower"] > row["full_lower"]:
                            row.update(full_lower=proof["lower"], witness=proof["word"])
                        verify_extension(args, proof)
                        print(stem, mode, "clairvoyant", proof, flush=True)
                    row["horizons"].append(result)
                    print(stem, mode, h, "optimal", result["value"], "full lower",
                          row["full_lower"], "peak", result["peak"], flush=True)
                    assert result["value"] >= row["full_lower"]
                    if result["value"] == row["full_lower"]:
                        break
                Path("hidden.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
