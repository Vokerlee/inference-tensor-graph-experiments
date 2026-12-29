"""Cross-check a short greedy certificate by enumeration of vote streams."""
from itertools import product
import json
from pathlib import Path
import random

from layout_apply import configuration
from layout_branches import profiles
from layout_greedy import screen
from layout_lookahead import evaluate, offline
from layout_portable import labeled


def alternative(game, word, maxima, contract):
    """Minimize over all rival mask words for one fixed greedy word."""
    layers, end, start = game
    same = free = end
    for layer, m, limit in reversed(list(zip(layers, word, maxima, strict=True))):
        def step(p, a, suffix):
            return min(c+suffix[f] for c, f, _ in layer[p][a])

        # Continuing to agree, taking an immediate veto, or after a
        # difference taking the best unconstrained future decision.
        changed = free if contract == "feedback" else same
        keep = tuple(min(step(p, m, same), step(p, 0, changed)) if m
                     else step(p, 0, same) for p in (0, 1))
        free = tuple(min(step(p, a, free) for a in (0, limit)) for p in (0, 1))
        same = keep
    return same[start]


def audit(game, maxima):
    report = screen(game, maxima)
    gaps = {name: 0 for name in report}
    layers, end, start = game
    for word in product(*[(0, m) if m else (0,) for m in maxima]):
        p, total = start, 0
        for i, (layer, m) in enumerate(zip(layers, word, strict=True)):
            terminal = end if i+1 == len(layers) else (0, 0)
            price, p, _ = min((c+terminal[f], f, k) for c, f, k in layer[p][m])
            total += price
        for name in report:
            ref = offline(*game, word)[0] if name == "word" else alternative(game, word, maxima, name)
            gaps[name] = max(gaps[name], total-ref)
    for name, response in report.items():
        new, old = response["masks"], response["rival_masks"]
        split = False
        for x, y, limit in zip(new, old, maxima, strict=True):
            assert x in (0, limit) and y in (0, limit)
            if name == "word":
                assert x == y
            if name != "feedback" or not split:
                assert y in (0, x)
            split |= x != y
        value = evaluate(*game, new, response["kernels"])
        ref = evaluate(*game, old, response["rival_kernels"])
        assert response["gap"] == value-ref == gaps[name]
        assert ref == offline(*game, old)[0]
    assert 0 <= gaps["word"] <= gaps["matched"] <= gaps["feedback"]
    return tuple(gaps.values())


def check():
    demo = json.loads(Path("docs/layout-prices.json").read_bytes())["profiles"]["demo"]
    assert audit(configuration(demo, 2), [1, 1]) == (0, 0, 2)
    assert audit(configuration(demo, 2), [1, 0]) == (0, 0, 0)
    rng = random.Random(3371)
    for _ in range(50):
        def row():
            bits = rng.randint(1, 3)
            return [(rng.randint(0, 4), f, f) for f in (0, 1) if bits & (1 << f)]
        n = rng.randint(1, 6)
        layers = [[[row(), row()] for _ in (0, 1)] for _ in range(n)]
        audit((layers, (rng.randint(0, 3), rng.randint(0, 3)), rng.randrange(2)),
              [rng.randrange(2) for _ in range(n)])
    base, extra = profiles()
    games = {**base, **extra, **labeled()}
    for mask in (7, 6):
        cases = []
        for name, game in games.items():
            value = audit(game, [mask]*11+[0])
            cases.append(value)
            print("excess", mask, name, *value)
        print("profiles", mask, len(cases), "exact", [column.count(0) for column in zip(*cases)],
              "worst", list(map(max, zip(*cases))))


if __name__ == "__main__":
    check()
