"""Audit a frozen controller and full-preview competitors on later captures.

All numeric comparisons are exact for the stored tables. An offline
competitor commits to minimum training cost and breaks ties by the
lexicographically first sequence of kernel IDs, without test feedback.
"""

from itertools import product
import json
from pathlib import Path
import random

from layout_controllers import compile_table, verify
from layout_hidden import combine
from layout_table import Dispatcher


def weighted(game, weights):
    """Combine the two prices without rounding, leaving the legal IDs intact."""
    layers, tail, start = game
    a, b = weights
    steps = [[[[(a*x+b*y, q, k) for x, y, q, k in edges] for edges in row]
              for row in stage] for stage in layers]
    return steps, [a*x+b*y for x, y in tail], start


def choose(edges, d):
    return min(edges, key=lambda e: (e[0]+e[1]*d, e[2]))


def offline_policy(game, word):
    layers, terminal, start = game
    d = terminal[1]-terminal[0]
    suffix = []
    for layer, letter in reversed(list(zip(layers, word, strict=True))):
        actions = [choose(row[letter], d) for row in layer]
        suffix.append(actions)
        d = actions[1][0]-actions[0][0]+d*(actions[1][1]-actions[0][1])
    ids = []
    p = start
    for actions in reversed(suffix):
        _, p, k = actions[p]
        ids.append(k)
    return ids


def measured(game, word, ids):
    layers, terminal, p = game
    value = 0
    for stage, m, k in zip(layers, word, ids, strict=True):
        (step, p, _), = [edge for edge in stage[p][m] if edge[2] == k]
        value += step
    return value+terminal[p]


def unknown_cost(plan, truth):
    """Worst true regret when a fixed price table selects the entire path."""
    train, end, start = plan
    test, tail, initial = truth
    assert start == initial
    d = end[1]-end[0]
    active = {(d, p, r): (tail[p]-tail[r], ()) for p, r in product(range(2), repeat=2)}
    for stage, layer in reversed(list(zip(train, test, strict=True))):
        out = {}
        for d in {key[0] for key in active}:
            for m in range(len(stage[0])):
                actions = [choose(row[m], d) for row in stage]
                delta = actions[1][0]-actions[0][0]+d*(actions[1][1]-actions[0][1])
                for p, (_, f, k) in enumerate(actions):
                    (cost, new, _), = [edge for edge in layer[p][m] if edge[2] == k]
                    assert f == new
                    for r, exits in enumerate(layer):
                        key = delta, p, r
                        for paid, q, _ in exits[m]:
                            value, word = active[d, f, q]
                            candidate = value+cost-paid, (m,)+word
                            if key not in out or candidate > out[key]:
                                out[key] = candidate
        active = out
    worst, word = max(pair for (_, p, r), pair in active.items() if p == r == start)
    chosen = offline_policy(plan, word)
    best = offline_policy(truth, word)
    assert measured(truth, word, chosen)-measured(truth, word, best) == worst
    return dict(excess=worst, word=word, kernels=chosen)


def check():
    rng = random.Random(19053)
    for i in range(60):
        n = 1+i%5

        def sample():
            layers = [[[[(rng.randrange(6), k%2, k) for k in range(3)]
                         for _ in range(2)] for _ in range(2)] for _ in range(n)]
            return layers, [rng.randrange(4), rng.randrange(4)], i%2

        a, b = sample(), sample()
        answers = []
        for word in product(range(2), repeat=n):
            paths = tuple(product(range(3), repeat=n))
            route = min(paths, key=lambda ids: measured(a, word, ids))
            assert list(route) == offline_policy(a, word)
            answers.append(measured(b, word, route)-min(measured(b, word, ids) for ids in paths))
        assert max(answers) == unknown_cost(a, b)["excess"]


def panel(model, workers, captures):
    assert len(captures) == 6
    h = workers if model == "axis" else 0
    args = combine(model, captures[:2], True)
    blob, stats = compile_table(*args, h)
    fitted = verify(Dispatcher(blob), *args)
    assert max(r["excess"] for r in fitted) == stats["guarantee"]
    alternatives = {name: weighted(args, w) for name, w in
                    (("first", (1, 0)), ("second", (0, 1)), ("mean", (1, 1)))}
    result = []
    for capture in captures[2:]:
        tested = combine(model, [capture, capture], True)
        truth = weighted(tested, (1, 0))
        left, right = verify(Dispatcher(blob), *tested)
        assert left == right
        trial = {"table": left}
        for label, other in alternatives.items():
            trial[label] = unknown_cost(other, truth)
        result.append(trial)
    summary = {k: max(t[k]["excess"] for t in result) for k in result[0]}
    print(model, workers, "design", stats["guarantee"], "later", summary, flush=True)
    return blob, dict(table=stats, design=fitted, tests=result, maximum=summary)


def audit(directory):
    check()
    for model in ("mobile", "axis"):
        for workers in (1, 2):
            raw = json.loads((directory/f"{model}-{workers}.json").read_bytes())
            _, checked = panel(model, workers, raw["captures"])
            assert json.loads(json.dumps(checked)) == raw["analysis"]


if __name__ == "__main__":
    import sys
    audit(Path(sys.argv[1]))
