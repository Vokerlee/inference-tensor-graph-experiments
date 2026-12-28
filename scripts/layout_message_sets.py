"""Audit approximate message sets by enumerating deterministic policies."""

from functools import cache
from itertools import combinations, product
import random

from layout_advice_test import optima
from layout_message_game import feasible


def coverage(game, bound):
    """Bit mask of completed words served by each single-message policy."""
    layers, end, start = game
    words = list(product(*[range(len(layer[0])) for layer in layers]))
    target = {w: (optima(game, w)[0]+bound, 1 << i) for i, w in enumerate(words)}

    @cache
    def policies(prefix, p, paid):
        if len(prefix) == len(layers):
            cap, bit = target[prefix]
            return {bit if paid+end[p] <= cap else 0}
        masks = {0}
        for m, edges in enumerate(layers[len(prefix)][p]):
            branch = set()
            for c, f, _ in edges:
                branch.update(policies(prefix+(m,), f, paid+c))
            masks = {a | b for a in masks for b in branch}
        return masks

    achievable = policies((), start, 0)
    policies.cache_clear()
    return achievable, (1 << len(words))-1


def messages(game, bound):
    available, full = coverage(game, bound)
    reached = {0}
    for size in range(1, full.bit_length()+1):
        reached = {a | b for a in reached for b in available}
        if full in reached:
            return size
    raise AssertionError("each word has at least one valid path")


def counterexample():
    # The first exit guesses the second symbol and the second guesses the last.
    layers = [[[[(int(i != 0 and p != m), f, f) for f in range(2)]
                for m in range(2 if i else 1)] for p in range(2)] for i in range(3)]
    game = layers, (0, 0), 0
    paths, full = coverage(game, 1)
    assert full == 15 and full not in paths
    for a, b in combinations((1, 2, 4, 8), 2):
        assert any(p & (a | b) == (a | b) for p in paths)
    assert [messages(game, b) for b in range(3)] == [4, 2, 1]
    assert not feasible(game, 1, 1)[0] and feasible(game, 2, 1)[0]


def check():
    counterexample()
    rng = random.Random(4597102)
    checks = 0
    for _ in range(180):
        def row():
            return [(rng.randrange(6), f, f)
                    for f in rng.choice(((0,), (1,), (0, 1), (0, 1)))]
        game = ([[[row(), row()] for _ in range(2)] for _ in range(3)],
                (rng.randrange(5), rng.randrange(5)), rng.randrange(2))
        for bound in range(4):
            k = messages(game, bound)
            assert feasible(game, k, bound)[0]
            assert k == 1 or not feasible(game, k-1, bound)[0]
            checks += 1
    print(checks, "policy-cover comparisons passed")
    print("Any pair can share one message, but all four words need two.")


if __name__ == "__main__":
    check()
