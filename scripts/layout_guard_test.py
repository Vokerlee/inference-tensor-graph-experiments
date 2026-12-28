"""Verify compiled masks, kernel identifiers, fallbacks and prices on all words."""

from collections import Counter
import json
from pathlib import Path
import random
import sys

from layout_branches import profiles
from layout_guard import compile_guard, example
from layout_recovery import exhaustive, forward
from layout_synthesis import options, synthesize


def check_packed(game, blob, count):
    """Independently maximize path excess with a rival seeing the same requests."""
    layers, end, start = game
    n = len(layers)
    width = len(layers[0][0])
    frontier = {(0, start, start): (0, 1)}
    states = []
    for i, layer in enumerate(layers):
        nxt = {}
        visited = set()
        for (u, p, q), (delta, words) in frontier.items():
            visited.add(u)
            for m in range(width):
                offset = 2*(u*width+m)
                k, dest = blob[offset:offset+2]
                if k == 255:
                    assert m != 0 and dest == 255
                    continue
                assert (dest == 255) == (i+1 == n)
                (cost, f), = [(v, y) for v, y, j in layer[p][m] if j == k]
                for v, y, j in layer[q][m]:
                    key = dest, f, y
                    excess = delta+cost-v
                    old, size = nxt.get(key, (excess, 0))
                    nxt[key] = max(old, excess), size+(words if j == k and p == q else 0)
        states.append(len(visited))
        frontier = nxt
    assert max(gap+end[p]-end[q] for (_, p, q), (gap, _) in frontier.items()) == 0
    assert sum(size for _, size in frontier.values()) == count
    assert 2*width*sum(states) == len(blob)
    return states


def mask_histogram(d, layers):
    """Over all input requests, count the first rejection and its block."""
    width = len(d.rows[0])
    live = Counter({0: 1})
    result = []
    for i in range(layers):
        nxt = Counter()
        rejected = 0
        for state, n in live.items():
            menu = d.menu(state)
            rejected += n*(width-len(menu))
            for m in menu:
                nxt[d.issue(state, m)[1]] += n
        result.append(rejected*width**(layers-1-i))
        live = nxt
    assert list(live) == [None] and sum(result)+live[None] == width**layers
    return result, live[None]


def product_control(game, required):
    masks = [s for s in options(3, "alphabet") if required.issubset(s)]
    return synthesize([game], [masks]*len(game[0]))["words"]


def report(game):
    d, count = compile_guard(game)
    f = forward(game, True)
    assert f["words"] == f["paths"] == f["both"] == count
    blob = d.pack()
    states = check_packed(game, blob, count)
    rejected, passed = mask_histogram(d, len(game[0]))
    assert count == passed
    product0 = product_control(game, {0})
    product07 = product_control(game, {0, 7})
    assert product07 <= product0 <= count
    for m in (0, 7):
        state = 0
        for _ in game[0]:
            _, state = d.issue(state, m)
        assert state is None
    return dict(words=count, product0=product0, product07=product07,
                states=states, first_reject=rejected, packed=blob.hex())


def test():
    example()
    rng = random.Random(901)
    for _ in range(100):
        def draw():
            costs = [(rng.randrange(4), f, f) for f in (0, 1)]
            return costs if rng.randrange(3) else [rng.choice(costs)]
        layers = [[[draw() for _ in range(2)] for _ in range(2)] for _ in range(3)]
        game = layers, (rng.randrange(4), rng.randrange(4)), rng.randrange(2)
        d, count = compile_guard(game)
        assert count == exhaustive(game, 2, True)[0]
        check_packed(game, d.pack(), count)


def run():
    test()
    base, extra = profiles()
    rows = {}
    for name, game in (base | extra).items():
        result = report(game)
        rows[name] = result
        print(name, *(result[k] for k in ("words", "product0", "product07")),
              max(result["states"]), len(result["packed"])//2, flush=True)
    return dict(cases=100, profiles=rows)


if __name__ == "__main__":
    text = json.dumps(run(), indent=2)+"\n"
    if len(sys.argv) > 1:
        assert Path(sys.argv[1]).read_text() == text
    else:
        Path("guard.json").write_text(text)
