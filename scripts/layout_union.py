"""Separate flexibility of one controller from coverage by any controller.

Every accepted prefix must permit an all-zero suffix within the
same allowance. All costs and deadlines below are integer table units.
"""

from functools import cache
from itertools import product
import json
from math import inf
from pathlib import Path
import random
import sys

from layout_branches import profiles
from layout_guard import compile_guard


def advance(layer, u, m):
    result = [inf, inf]
    for p, price in enumerate(u):
        for c, f, _ in layer[p][m]:
            result[f] = min(result[f], price+c)
    return tuple(result)


def restore(u, tail):
    return min(a+b for a, b in zip(u, tail, strict=True))


def initial(start):
    return (0, inf) if start == 0 else (inf, 0)


def joint(game):
    layers, end, start = game

    @cache
    def worst(i, u, p):
        if i == len(layers):
            return end[p]-restore(u, end)
        values = []
        for m, actions in enumerate(layers[i][p]):
            v = advance(layers[i], u, m)
            t = min(v)
            w = tuple(x-t for x in v)
            values.append(min(c-t+worst(i+1, w, f) for c, f, _ in actions))
        return max(values)

    return worst(0, initial(start), start)


def test(game, budget, *, count=False):
    """Either count individually supportable words, or find one impossible word.

    For a fixed normalized offline vector u, a greater vector of surviving
    costs is harder to complete. Keep maximal vectors only when checking
    universality. Count mode retains all distinct states and multiplicities.
    """
    layers, end, start = game
    zero = [end]
    for layer in reversed(layers):
        zero.append(tuple(min(c+zero[-1][f] for c, f, _ in row[0]) for row in layer))
    zero.reverse()
    root = initial(start)
    frontier = {root: {root: 1 if count else []}}
    for i, layer in enumerate(layers):
        following = {}
        for u, states in frontier.items():
            for m in range(len(layer[0])):
                v = advance(layer, u, m)
                limit = restore(v, zero[i+1])+budget
                t = min(v)
                w = tuple(x-t for x in v)
                for costs, source in states.items():
                    new = advance(layer, costs, m)
                    kept = tuple(x-t if x+b <= limit else inf
                                 for x, b in zip(new, zero[i+1], strict=True))
                    if min(kept) == inf:
                        if not count:
                            return source+[m]+[0]*(len(layers)-i-1)
                        continue
                    dest = following.setdefault(w, {})
                    if count:
                        dest[kept] = dest.get(kept, 0)+source
                    else:
                        x, y = kept
                        if any(a >= x and b >= y for a, b in dest):
                            continue
                        for z in [s for s in dest if s[0] <= x and s[1] <= y]:
                            del dest[z]
                        dest[kept] = source+[m]
        frontier = following
    if count:
        return sum(sum(row.values()) for row in frontier.values())
    return None


def separate(game, upper):
    assert test(game, upper) is None
    low = -1
    while low+1 < upper:
        middle = (low+upper)//2
        if test(game, middle) is None:
            upper = middle
        else:
            low = middle
    return upper, test(game, low) if low >= 0 else None


def exhaustive(game):
    """On short chains, use raw paths and enumerate all zero completions."""
    layers, end, start = game
    n = len(layers)
    all_words = list(product(*(range(len(layer[0])) for layer in layers)))

    @cache
    def finish(p, word):
        if not word:
            return end[p]
        actions = layers[n-len(word)][p][word[0]]
        return min(c+finish(f, word[1:]) for c, f, _ in actions)

    def path(i, p, cost, word):
        suffix = (0,)*(n-i)
        gap = cost+finish(p, suffix)-finish(start, word[:i]+suffix)
        if i == n:
            return gap
        return max(gap, min(path(i+1, f, cost+c, word)
                            for c, f, _ in layers[i][p][word[i]]))

    def all_requests(prefix, p, cost):
        if len(prefix) == n:
            return cost+end[p]-finish(start, prefix)
        return max(min(all_requests(prefix+(m,), f, cost+c) for c, f, _ in actions)
                   for m, actions in enumerate(layers[len(prefix)][p]))

    gaps = {w: path(0, start, 0, w) for w in all_words}
    high = all_requests((), start, 0)
    assert high == joint(game)
    low, witness = separate(game, high)
    assert low == max(gaps.values())
    if low:
        assert gaps[tuple(witness)] == low
    for budget in {0, low//2, low, high}:
        assert test(game, budget, count=True) == sum(g <= budget for g in gaps.values())


def run():
    rng = random.Random(227)
    for _ in range(120):
        def draw():
            mask = rng.randrange(1, 4)
            return tuple((rng.randrange(7), f, f) for f in (0, 1) if mask & (1 << f))
        layers = [[[[*draw()] for _ in range(3)] for _ in (0, 1)] for _ in range(3)]
        exhaustive((layers, (rng.randrange(5), rng.randrange(5)), rng.randrange(2)))

    result = {}
    base, extra = profiles()
    for name, game in (base | extra).items():
        high = joint(game)
        low, witness = separate(game, high)
        exact = test(game, 0, count=True)
        assert exact == compile_guard(game)[1]
        result[name] = dict(individual=low, common=high, witness=witness, exact=exact)
        print(name, low, high, high-low, flush=True)
    return dict(exhaustive=120, profiles=result)


if __name__ == "__main__":
    text = json.dumps(run(), indent=2)+"\n"
    if len(sys.argv) > 1:
        assert Path(sys.argv[1]).read_text() == text
    else:
        Path("union.json").write_text(text)
