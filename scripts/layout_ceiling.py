"""A full-preview ceiling for robust dispatch on one critical word.

Fix each possible path for this word, then let an adversary price it
and choose a competing path. Enumerate nondominated partial paths rather
than cross products of implementations.
"""

from fractions import Fraction
from itertools import product
import json
from pathlib import Path
import sys

from layout_drift import REPLAY, read


def choices(token):
    for k, digits in enumerate(product(range(3), repeat=3)):
        if sum((d == 2) << j for j, d in enumerate(digits)) == token:
            yield k


def exit_of(k):
    return int(k % 3 == 1)


def components(row, incoming, k):
    use = [0]*29
    use[k] = row["cost"][k]
    if (k//9 != 0) != incoming:
        use[27+incoming] = row["transpose"][incoming]
    return use


def adversary(prices, token, mode, a, b):
    """Integer-scaled differences for each pair of decisions at this block."""
    menu = tuple(choices(token))
    costs = {(p, k): components(prices, p, k) for p in (0, 1) for k in menu}
    edges = {}
    for pair, own in costs.items():
        against = [[], []]
        for (q, k), other in costs.items():
            direct = sum(own)-sum(other)
            sensitivity = abs(direct) if mode == "block" else sum(
                abs(x-y) for x, y in zip(own, other, strict=True))
            against[exit_of(k)].append((q, b*direct+a*sensitivity))
        edges[pair] = against
    return edges


def reduce_paths(points):
    """Smaller worst differences in all four coordinates are preferable."""
    saved = {}
    for point in sorted(points):
        if not any(all(i <= j for i, j in zip(prior, point, strict=True)) for prior in saved):
            saved[point] = points[point]
    return saved


def optimum(records, word, mode, rho, prune=True):
    """Each point contains the worst partial losses vs each rival layout in A,B."""
    a, b = rho.numerator, rho.denominator
    missing = -float("inf")
    states = [{(0, missing, 0, missing): ()}, {}]
    for i, token in enumerate(word):
        edges = [adversary(r["rows"][i], token, mode, a, b) for r in records]
        children = [{}, {}]
        for p, paths in enumerate(states):
            for k in choices(token):
                transitions = [step[p, k] for step in edges]
                for point, path in paths.items():
                    result = tuple(max((point[2*j+q]+loss for q, loss in options),
                                       default=missing)
                                   for j, step in enumerate(transitions) for options in step)
                    children[exit_of(k)].setdefault(result, path+(k,))
        states = list(map(reduce_paths, children)) if prune else children

    def close(point, p):
        return max(point[2*j+q]+r["final_ns"]*((p-q)*b+abs(p-q)*a)
                   for j, r in enumerate(records) for q in (0, 1))

    value, path = min((close(point, p), path)
                      for p, paths in enumerate(states) for point, path in paths.items())
    return Fraction(value, b), path


def verify(data):
    results = {}
    for key, proof in data.items():
        records = [read(REPLAY/f"{key[:-3]}-{j}.json") for j in (0, 1)]
        for mode in ("entry", "block"):
            candidates = [(Fraction(*r["radius"]), r["word"]) for r in proof[mode]
                          if r.get("word")]
            if len(candidates) != len(proof[mode]):
                continue
            rho, word = min(candidates)
            best, path = optimum(records, word, mode, rho)
            assert best <= proof["budget"]
            gap = proof["budget"]-best
            # Dropping dominated partial paths must not alter any minimum.
            for small in (word[:4], [0, 0, 0], [7, 7, 7], [5, 6, 3]):
                assert optimum(records, small, mode, rho)[0] == optimum(
                    records, small, mode, rho, prune=False)[0]
            print(key, mode, "remaining slack (ns)", gap, "word", "".join(map(str, word)))
            results[key+"-"+mode] = dict(word=word, radius=[rho.numerator, rho.denominator],
                                         best=[best.numerator, best.denominator], path=list(path))
    return results


if __name__ == "__main__":
    result = verify(read(Path(sys.argv[1])))
    if len(sys.argv) > 2:
        assert result == read(Path(sys.argv[2]))
    else:
        Path("ceiling.json").write_text(json.dumps(result, indent=2)+"\n")
