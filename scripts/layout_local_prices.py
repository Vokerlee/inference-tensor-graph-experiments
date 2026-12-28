"""Identify decisions certified locally for every continuation price model."""

from collections import Counter
import json
from pathlib import Path
import random

from layout_advance import datasets
from layout_backlog import pending, successor
from layout_lookahead import extrema, step
from layout_price_horizon import premium_ranges


def compatible(prices, table, winner):
    """Can one common downstream premium make winner optimal for every mask?"""
    low, high = float("-inf"), float("inf")
    for own, other in zip(table[winner], table[1-winner], strict=True):
        base = {f: prices[winner]+c for c, f, _ in own}
        for c, f, _ in other:
            rival = prices[1-winner] + c
            if base.get(f, float("inf")) <= rival:
                continue
            if 1-f not in base:
                return False
            if f == 0:
                high = min(high, rival - base[1])
            else:
                low = max(low, base[0] - rival)
    return low <= high


def classify(layers, terminal, start):
    """Count prefix occurrences, keeping both a local and an actual decision."""
    initial = (None, 0) if start else (0, None)
    states = Counter({initial: 1})
    limits = premium_ranges(layers, terminal)
    complete = extrema(layers, terminal)
    results = []
    for j in range(1, len(layers)):
        following = Counter()
        for prices, freq in states.items():
            for m in range(len(layers[j-1][0])):
                pair, _ = successor(layers[j-1], prices, m)
                following[pair] += freq

        lower, upper = limits[j][0]
        values = [step(layers[j], m, d) for m in range(len(layers[j][0]))
                  for d in (lower, upper)]
        local = min(values), max(values)
        stats = Counter()
        for pair, freq in following.items():
            if None in pair:
                stats["single"] += freq
                continue
            # At the last unread table use free downstream prices even
            # though the actual restoration cost is already known.
            ambiguous = bool(pending(pair, complete[j], 0, False))
            if not pending(pair, local, 0, False):
                assert not ambiguous
                stats["release"] += freq
            elif not any(compatible(pair, layers[j], p) for p in (0, 1)):
                assert ambiguous
                stats["wait"] += freq
            else:
                stats["dependent_wait" if ambiguous else "dependent_release"] += freq
        assert sum(stats.values()) == sum(following.values())
        results.append(dict(sorted(stats.items())))
        states = following
    return results


def validate():
    rng = random.Random(38455)
    for _ in range(1000):
        def edges():
            return [(rng.randrange(6), f, f) for f in rng.choice([(0,), (1,), (0, 1)])]

        table = [[edges() for _ in range(4)] for _ in range(2)]
        prices = (rng.randrange(6), rng.randrange(6))
        # All interval endpoints for costs in 0..5 lie in [-10,10].
        possible = set()
        for d in range(-11, 12):
            winners = {0, 1}
            for m in range(4):
                cost = [prices[p]+min(c+d*f for c, f, _ in table[p][m]) for p in (0, 1)]
                winners &= {p for p in (0, 1) if cost[p] == min(cost)}
            possible.update(winners)
        assert possible == {p for p in (0, 1) if compatible(prices, table, p)}
    return 1000


def study():
    data = {}
    for key, group in datasets():
        if len(group) == 1:
            rows = classify(*group[key])
            data[key] = rows
            print(key, sorted({k for row in rows for k in row}))
    assert len(data) == 32
    return {"enumerated_cases": validate(), "profiles": data}


if __name__ == "__main__":
    Path("local.json").write_text(json.dumps(study(), indent=2) + "\n")
