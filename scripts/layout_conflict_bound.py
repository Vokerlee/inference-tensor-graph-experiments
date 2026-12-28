"""Independently bound mask counts by pairs of words with opposite exits."""

from functools import lru_cache
import json
from math import prod

from layout_advice_test import ROOT, optima
from layout_alphabets import panel
from layout_cuts import extend, frontiers, normalize
from layout_lookahead import transitions


def price_test(game):
    layers, end, start = game
    before, after = frontiers(layers, start, end)

    def cut(i):
        # Mask j is read next. Propagate both actual prefix prices and all
        # possible suffix prices. No locally safe dispatcher is assumed.
        layer = layers[i]
        heads, later = list(before[i]), list(before[i+1])
        tails, prior = list(after[i+1]), list(after[i])
        images = [[later.index(normalize(extend(layer, h, m))) for m in range(8)]
                  for h in heads]
        preimages = [[1 << prior.index(normalize(extend(layer, t, m, True)))
                     for m in range(8)] for t in tails]

        @lru_cache(None)
        def advance(state, choice):
            legal, futures = state
            back = 0
            for q, row in enumerate(preimages):
                if futures & (1 << q):
                    for m in choice:
                        back |= row[m]
            safe = 0
            for j, (a, b) in enumerate(heads):
                if any(not (legal & (1 << images[j][m])) for m in choice):
                    continue
                if a is not None and b is not None:
                    differences = [a+x-b-y for k, (x, y) in enumerate(prior) if back & (1 << k)]
                    if min(differences) < 0 < max(differences):
                        continue
                safe |= 1 << j
            return safe, back

        return advance

    return [cut(i) for i in range(len(layers))], ((1 << len(before[-1]))-1, 1)


def choices(mode):
    rows = []
    for subset in range(1, 256):
        a = tuple(m for m in range(8) if subset & (1 << m))
        # A Cartesian product of binary choices fills its projected cube.
        shape = prod(len({m & (1 << p) for m in a}) for p in (0, 1, 2))
        if mode == "alphabet" or (shape == len(a) and
                (mode == "either" or (0 if mode == "fp32" else 7) in a)):
            rows.append(a)
    return rows


def bound(games, mode):
    """Use literal sets of suffix prices. No dominance pruning."""
    options = choices(mode)
    controllers = [price_test(g) for g in games]
    scores = {tuple(start for _, start in controllers): 1}
    widths = []
    for i in reversed(range(12)):
        extended = {}
        for state, count in scores.items():
            for a in options:
                target = []
                for (checks, _), source in zip(controllers, state, strict=True):
                    entry = checks[i](source, a)
                    if not entry[0]:
                        break
                    target.append(entry)
                else:
                    t = tuple(target)
                    extended[t] = max(extended.get(t, 0), count*len(a))
        widths.append(len(extended))
        scores = extended
        for checks, _ in controllers:
            checks[i].cache_clear()
    return max(scores.values()), widths


def check_feasible(game, plan):
    layers, end, start = game
    assert len(layers) == len(plan)
    tests, state = price_test(game)
    for check, letters in reversed(list(zip(tests, plan, strict=True))):
        state = check(state, tuple(letters))
    assert state[0] == 1


def check_edges(profiles, anchor, row):
    fixed = row["common"]["fixed"]
    for raw, (name, i, a, b) in row["witnesses"].items():
        union = sum(((x ^ anchor) | (y ^ anchor)) << (3*j)
                    for j, (x, y) in enumerate(zip(a, b, strict=True)))
        assert union == int(raw) and union & fixed
        assert a[:i] == b[:i]
        assert optima(profiles[name], a)[1][i-1] == {1}
        assert optima(profiles[name], b)[1][i-1] == {0}


def main():
    profiles = {name: transitions(k, raw["rows"], raw["final_ns"])[:3]
                for name, k, raw in panel() if k == "axis"}
    assert len(profiles) == 16
    data = json.loads((ROOT/"synthesis.json").read_text())
    anchored = json.loads((ROOT/"feedback.json").read_text())
    for anchor, mode in ((0, "fp32"), (7, "int8")):
        row = anchored["axis"][str(anchor)]
        check_edges(profiles, anchor, row)
        for name, entry in row["individual"].items():
            assert 2**entry["free"] == data[mode]["individual"][name]
        assert 2**row["common"]["free"] == data[mode]["common"]["words"]
    assert all(v["common"]["free"] == 32 for v in anchored["mobile"].values())

    for mode, record in data.items():
        plan = record["common"]["plan"]
        assert all(tuple(a) in choices(mode) for a in plan)
        expected = prod(map(len, plan))
        assert expected == record["common"]["words"]
        for game in profiles.values():
            check_feasible(game, plan)
        print(mode, "feasible", expected, flush=True)

    for mode in ("either", "alphabet"):
        names = ["later-axis-2-0", "later-axis-1-3", "axis-2-0", "axis-2-1",
                 "later-axis-2-4", "later-axis-2-5", "later-axis-2-1", "later-axis-2-3"]
        answer, widths = bound([profiles[name] for name in names], mode)
        print(mode, "upper", answer, widths, flush=True)
        assert answer == data[mode]["common"]["words"]


if __name__ == "__main__":
    main()
