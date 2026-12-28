"""What is the smallest precision change budget that breaks a deadline?

Given a nominal mask at each block, count individual precision-bit changes.
The controller promises at most this many changes in the entire word.
"""

from itertools import product
import json
from pathlib import Path
import random
import sys

from layout_cuts import cut_costs, extend, normalize
from layout_lookahead import transitions


def distance(a, b):
    return sum((x ^ y).bit_count() for x, y in zip(a, b, strict=True))


def advance(layers, source, nominal, backward=False):
    """Keep the closest string for each normalized pair of boundary prices."""
    states = [{normalize(source): (0, ())}]
    indices = range(len(layers))
    for i in reversed(indices) if backward else indices:
        table, fresh = layers[i], {}
        for pair, (cost, part) in states[-1].items():
            for m in range(len(table[0])):
                dest = normalize(extend(table, pair, m, backward))
                word = (m,)+part if backward else part+(m,)
                value = cost+(m ^ nominal[i]).bit_count(), word
                if dest not in fresh or value < fresh[dest]:
                    fresh[dest] = value
        states.append(fresh)
    return states[::-1] if backward else states


def threshold(layers, terminal, start, nominal, delay):
    """Find a closest pair of words forcing opposite outputs at a cut."""
    source = (None, 0) if start else (0, None)
    prefixes = advance(layers, source, nominal)
    suffixes = advance(layers, terminal, nominal, backward=True)
    best = None
    for i in range(1, len(layers)-delay):
        end = i+delay
        alphabet = [range(len(table[0])) for table in layers[i:end]]
        for visible in product(*alphabet):
            extra = distance(visible, nominal[i:end])
            tails = []
            for state, path in suffixes[end].items():
                for j in reversed(range(i, end)):
                    state = extend(layers[j], state, visible[j-i], True)
                tails.append((state[1]-state[0], path))
            for prefix, (paid, word) in prefixes[i].items():
                if None in prefix:
                    continue
                choices = [None, None]
                for premium, candidate in tails:
                    gap = prefix[1]-prefix[0]+premium
                    if gap:
                        f = int(gap < 0)
                        if choices[f] is None or candidate < choices[f]:
                            choices[f] = candidate
                if None in choices:
                    continue
                radius = paid+extra+max(cost for cost, _ in choices)
                if best is not None and radius >= best["radius"]:
                    continue
                words = [word+visible+part for _, part in choices]
                values = [cut_costs(layers, terminal, start, seq, i) for seq in words]
                assert values[0][0] < values[0][1] and values[1][1] < values[1][0]
                assert max(distance(nominal, seq) for seq in words) == radius
                best = dict(radius=radius, cut=i, words=words, prices=values)
    return best


def brute(layers, terminal, start, nominal, delay):
    """Enumerate all words and use unnormalized cut prices as a small oracle."""
    answers = []
    for cut in range(1, len(layers)-delay):
        costs = {}
        for word in product(*(range(len(t[0])) for t in layers)):
            a, b = cut_costs(layers, terminal, start, word, cut)
            # Small oracle instances have two reachable destinations.
            if a == b:
                continue
            prefix = word[:cut+delay]
            sides = costs.setdefault(prefix, [set(), set()])
            sides[int(a > b)].add(distance(word, nominal))
        answers.extend(max(min(a), min(b)) for a, b in costs.values() if a and b)
    return min(answers, default=None)


def check():
    rng = random.Random(4659)
    cases = 0
    for n in range(2, 7):
        for _ in range(24):
            def edges():
                return ((rng.randrange(6), 0, 0), (rng.randrange(6), 1, 1))
            layers = [[[edges(), edges()] for _ in range(2)] for _ in range(n)]
            args = layers, (rng.randrange(5), 0), rng.randrange(2), [rng.randrange(2) for _ in layers]
            for h in range(n):
                certificate = threshold(*args, h)
                assert (certificate and certificate["radius"]) == brute(*args, h)
                cases += 1
    return cases


def main(folder):
    result = dict(checks=check(), profiles={})
    for path in sorted(folder.glob("*.json")):
        capture = json.loads(path.read_bytes())
        name = path.stem.split("-")[0]
        args = transitions(name, capture["rows"], capture["final_ns"])[:3]
        rows = result["profiles"][path.stem] = {}
        for key in ("0", "25", "50", "100"):
            nominal = capture["words"][key]
            tests = [threshold(*args, nominal, delay) for delay in range(capture["h"]+1)]
            assert tests[-1] is None and all(tests[:-1])
            radii = [item["radius"] for item in tests[:-1]]
            assert all(x > 0 for x in radii) and radii == sorted(radii)
            rows[key] = tests[:-1]
            print(path.stem, key, radii)
    assert len(result["profiles"]) == 8
    Path("exceptions.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
