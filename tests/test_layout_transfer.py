"""Exhaustive controls independent of the two-layout recurrences."""
import itertools
from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from layout_regret import direct, solve
from layout_transfer import compile_trial, describe, immediate_route, make_game, static


def realize(loss):
    """Two requests, two layouts and a prescribed worst excess at each delay."""
    assert loss and loss[-1] == 0
    assert all(a >= b for a, b in zip(loss, loss[1:]))
    n = len(loss)
    penalty = (n+1)*loss[0]+1
    layers = []

    def price(i, p, m, f):
        if i == 0:
            return 0
        if m:
            return penalty if f else (1-p)*loss[i-1]
        return penalty if f != p else 0

    for i in range(n):
        # A common unit per block makes every transition strictly positive.
        layers.append([[tuple((1+price(i, p, m, f), f, 2*m+f) for f in (0, 1))
                        for m in (0, 1)] for p in (0, 1)])
    return layers, (0, loss[0]), 0


class TestTransfer(unittest.TestCase):
    def test_every_small_delay_curve(self):
        # direct() enumerates physical paths and plays the decision game
        # without the dynamic program's normalization or state merging.
        curves = comparisons = 0
        for n in range(1, 7):
            for seq in itertools.combinations_with_replacement(range(4), n-1):
                target = seq[::-1] + (0,)
                game = realize(target)
                curves += 1
                for d, wanted in enumerate(target):
                    self.assertEqual(direct(*game, d), wanted, (target, d))
                    self.assertEqual(solve(*game, d)["excess_ns"], wanted, (target, d))
                    comparisons += 1
        self.assertEqual(curves, 126)
        print(f"{curves} preview curves, {comparisons} delay checks")

    def test_all_paths(self):
        rng = random.Random(4513)
        for _ in range(32):
            options = [(0, 0), (0, 1), (1, 0), (0, 1)]
            charges = [[[rng.randrange(15), rng.randrange(15)] for _ in options]
                       for i in range(4)]
            start, end = rng.randrange(2), [4, 2]
            game = make_game(dict(options=options, costs=charges, start=start, terminal=end))
            by_word = {}
            for route in itertools.product(range(len(options)), repeat=4):
                p, price, word = start, 0, ()
                for i, k in enumerate(route):
                    price += charges[i][k][p]
                    m, p = options[k]
                    word += (m,)
                by_word.setdefault(word, []).append((price + end[p], route))
            expected = {w: min(rows)[0] for w, rows in by_word.items()}
            for b in range(5):
                self.assertEqual(static(game, b), min((v, w) for w, v in expected.items()
                                                      if not w[-1] and sum(w) <= b))
            result, policy = compile_trial(game)
            fixed = result["fixed"]
            best = expected[fixed], 4
            for i in range(3):
                if fixed[i]:
                    continue
                other = fixed[:i] + (1,) + fixed[i+1:]
                def prefixes(w):
                    return {route[:i] for v, route in by_word[w] if v == expected[w]}
                if prefixes(fixed) & prefixes(other) and expected[other] < expected[fixed]:
                    best = min(best, (expected[other], i))
            self.assertEqual(best, (result["alternate_ns"],
                                    4 if result["site"] is None else result["site"]))
            for word in (fixed, result["alternate"]):
                route = immediate_route(game, policy, word)
                self.assertIn((expected[word], tuple(route)), by_word[word])
            self.assertEqual(sum(describe(game)["peak"].values()), 16)


if __name__ == "__main__":
    unittest.main()
