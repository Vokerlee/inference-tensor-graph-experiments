"""Distinguish identical worst losses from identical kernel decisions."""

from collections import Counter
from functools import cache
from itertools import product
import json
from pathlib import Path
import random
import sys

from layout_chronology import audit, choose, measured, offline_policy, weighted
from layout_controllers import compile_table
from layout_hidden import combine
from layout_table import Dispatcher


def agreement(blob, game):
    """Count mean-optimal paths and lexicographic winners on all request words."""
    policy = Dispatcher(blob)
    train, end, initial = game
    n, size, h = policy.n, policy.size, policy.h

    @cache
    def visit(i, r, pending, p):
        if i == n:
            return Counter({(end[1]-end[0], True, True): 1})
        out = Counter()
        for token in range(size if i+h < n else 1):
            m, *rest = pending+((token,) if i+h < n else ())
            selected, link = policy.transition(i, r, token)
            (paid, f, _), = [edge for edge in train[i][p][m] if edge[2] == selected]
            children = visit(i+1, link, tuple(rest), f)
            for (d, optimal, same), count in children.items():
                actions = [choose(row[m], d) for row in train[i]]
                prices = [a+q*d for a, q, _ in actions]
                out[prices[1]-prices[0], optimal and paid+f*d == prices[p],
                    same and selected == actions[p][2]] += count
        return out

    counts = Counter()
    for j, prefix in enumerate(product(range(size), repeat=h)):
        for (_, optimal, same), nwords in visit(0, policy.first(j), prefix, initial).items():
            assert not same or optimal
            counts[optimal, same] += nwords
    visit.cache_clear()
    assert sum(counts.values()) == size**n
    return counts[True, True], counts[True, False], counts[False, False]


def brute_check():
    rng = random.Random(563)
    for case in range(24):
        n = 1+case%5
        layers = [[[[(rng.randrange(4), rng.randrange(4), k%2, k) for k in range(3)]
                    for _ in range(2)] for _ in range(2)] for _ in range(n)]
        args = layers, [(1, 0), (0, 1)], case%2
        blob, _ = compile_table(*args, min(case%3, n-1))
        game = weighted(args, (1, 1))
        brute = [0, 0, 0]
        for word in product(range(2), repeat=n):
            policy = Dispatcher(blob)
            ids = [k for letter in word for k in policy.feed(letter)]
            first = offline_policy(game, word)
            a, b = measured(game, word, ids), measured(game, word, first)
            assert a >= b
            brute[0 if ids == first else 1 if a == b else 2] += 1
        assert tuple(brute) == agreement(blob, game)


def main(root):
    audit(root)
    brute_check()
    for path in sorted(root.glob("*-?.json")):
        data = json.loads(path.read_bytes())
        assert len(data["outputs"]) == 6 and all(len(row) == 10 for row in data["outputs"])
        assert all(len(key) == 64 for row in data["outputs"] for key in row)
        args = combine(data["model"], data["captures"][:2], True)
        blob, _ = compile_table(*args, data["analysis"]["table"]["h"])
        counts = agreement(blob, weighted(args, (1, 1)))
        print("Kernel agreement", path.stem, *counts)
    assert len(list(root.glob("*-?.json"))) == 4


if __name__ == "__main__":
    main(Path(sys.argv[1]))
