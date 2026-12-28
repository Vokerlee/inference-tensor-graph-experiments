"""Price a hard lookahead limit in worst additive excess over offline DP."""

from functools import cache
from itertools import product
import json
from pathlib import Path
import random
import sys

from layout_cuts import extend, normalize
from layout_lookahead import evaluate, offline, transitions


def solve(layers, terminal, start, h):
    n = len(layers)
    alphabet = range(len(layers[0][0]))
    source = (0, None) if start == 0 else (None, 0)
    initial = min(h+1, n)

    @cache
    def advance(i, u, mask):
        v = extend(layers[i], u, mask)
        return normalize(v), min(x for x in v if x is not None)

    @cache
    def worst(i, p, u, pending):
        # The adversary supplies the next missing letter. The maximum
        # only ranges over information still hidden at the last decision.
        if i == n:
            optimum = min(x+terminal[q] for q, x in enumerate(u) if x is not None)
            return terminal[p]-optimum, ()
        if i+len(pending) < n:
            windows = (pending+(m,) for m in alphabet)
        else:
            windows = (pending,)
        return max((choose(i, p, u, word)[0], word) for word in windows)

    def choose(i, p, u, window):
        v, shift = advance(i, u, window[0])
        return min((c-shift+worst(i+1, f, v, window[1:])[0], f, k)
                   for c, f, k in layers[i][p][window[0]])

    value, window = max((choose(0, start, source, w)[0], w)
                        for w in product(alphabet, repeat=initial))
    p, u, word, route = start, source, [], []
    for i in range(n):
        _, p, k = choose(i, p, u, window)
        route.append(k)
        word.append(window[0])
        u, _ = advance(i, u, window[0])
        _, window = worst(i+1, p, u, window[1:])
    optimum, reference = offline(layers, terminal, start, tuple(word))
    actual = evaluate(layers, terminal, start, tuple(word), route)
    assert actual-optimum == value >= 0
    visited = worst.cache_info().currsize
    worst.cache_clear()
    advance.cache_clear()
    return dict(excess_ns=value, word=word, route=route, best=reference,
                cost_ns=actual, minimum_ns=optimum, continuation_states=visited)


def direct(layers, terminal, start, h):
    """Small games with no normalization, merging, or incremental reference."""
    n = len(layers)
    alphabet = range(len(layers[0][0]))
    baseline = {}
    for word in product(alphabet, repeat=n):
        paths = [(start, 0)]
        for table, m in zip(layers, word, strict=True):
            paths = [(f, paid+c) for p, paid in paths for c, f, _ in table[p][m]]
        baseline[word] = min(paid+terminal[f] for f, paid in paths)

    def play(i, p, paid, revealed):
        if i == n:
            return paid+terminal[p]-baseline[revealed]
        if len(revealed) < min(n, i+h+1):
            return max(play(i, p, paid, revealed+(m,)) for m in alphabet)
        return min(play(i+1, f, paid+c, revealed)
                   for c, f, _ in layers[i][p][revealed[i]])

    return play(0, start, 0, ())


def check():
    rng = random.Random(19071)
    games = 0
    for n in range(2, 6):
        for _ in range(50):
            def edges():
                outputs = rng.choice([(0,), (1,), (0, 1), (0, 1)])
                return tuple((rng.randrange(11), f, f) for f in outputs)
            tables = [[[edges(), edges()] for _ in range(2)] for _ in range(n)]
            args = tables, (rng.randrange(8), rng.randrange(8)), rng.randrange(2)
            for h in range(n):
                assert solve(*args, h)["excess_ns"] == direct(*args, h)
                games += 1
    return games


def main(folder):
    report = {"games": check()}
    for path in sorted(folder.glob("*.json")):
        record = json.loads(path.read_bytes())
        name = path.stem.split("-")[0]
        args = transitions(name, record["rows"], record["final_ns"])[:3]
        results = [solve(*args, h) for h in range(record["h"]+1)]
        values = [r["excess_ns"] for r in results]
        assert values[-1] == 0 and all(t > 0 for t in values[:-1])
        assert values == sorted(values, reverse=True)
        assert values[0] <= record["greedy"]["greedy_gap_ns"]
        report[path.stem] = results
        print(path.stem, values, flush=True)
    assert len(report) == 9
    Path("regret.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
