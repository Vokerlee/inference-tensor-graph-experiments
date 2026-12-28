"""Check the deadline recursion independently, then reprice the frozen profiles."""

from functools import cache
from itertools import product
import json
from pathlib import Path
import random
import sys

from layout_calendar import Deadlines, isolated_barrier
from layout_lookahead import transitions


ROOT = Path("reports/statistics/2026-12-28-layout-dispatch")
REPLAY = ROOT.parent/"2026-12-28-layout-lookahead"/"replay"


def direct(game, words, times):
    """Forward game with explicit time and all deterministic next actions."""
    layers, end, initial = game
    n = len(times)

    def walk(word, i, layout, clock):
        if i == n:
            return clock+end[layout]
        return min(walk(word, i+1, out, max(times[i], clock)+cost)
                   for cost, out, _ in layers[i][layout][word[i]])

    targets = {w: walk(w, 0, initial, 0) for w in words}

    @cache
    def solve(i, layout, clock, active):
        if i == n:
            return clock+end[layout]-targets[active[0]]
        known = sum(t <= clock for t in times)
        choices = []
        if known < n:
            choices.append(reveal(i, layout, times[known], active))
        if i < known:
            for cost, out, _ in layers[i][layout][active[0][i]]:
                choices.append(reveal(i+1, out, clock+cost, active))
        return min(choices)

    def reveal(i, layout, clock, active):
        known = sum(t <= clock for t in times)
        groups = {}
        for w in active:
            groups.setdefault(w[:known], []).append(w)
        return max(solve(i, layout, clock, tuple(group)) for group in groups.values())

    return reveal(0, initial, 0, words)


def audit():
    gen = random.Random(802)
    for k in range(500):
        n = 1+k%5
        width = 2+k%2
        times = [0]+sorted(gen.randrange(15) for _ in range(n-1))
        words = [w for w in product(range(2), repeat=n) if gen.randrange(4)] or [(0,)*n]

        def edges():
            result = [(gen.randrange(7), f, f) for f in range(width) if gen.randrange(3)]
            return result or [(0, 0, 0)]

        game = ([[[edges(), edges()] for _ in range(width)] for _ in range(n)],
                [gen.randrange(4) for _ in range(width)], gen.randrange(width))
        oracle = direct(game, words, times)
        assert Deadlines(game, words, times).minimax() == oracle
    # Without a barrier, exit 0 wins both words. At time 5 the barrier
    # absorbs the cost of exit 1, which now strictly wins on word 00.
    first = [[[(1, 0, 0), (5, 1, 1)]]] * 2
    second = [[[(4, 0, 0)], [(2, 0, 0)]], [[(1, 0, 0)], [(5, 0, 0)]]]
    tiny = ([first, second], [0, 0], 0)
    for release in range(10):
        times = [0, release]
        words = [(0, 0), (0, 1)]
        assert Deadlines(tiny, words, times).minimax() == direct(tiny, words, times)
    assert Deadlines(tiny, words, [0, 5]).minimax() == 3
    # Each penultimate exit is available from every entry. Include
    # unequal terminal costs and up to three boundary layouts.
    for k in range(120):
        n = 2+k%3
        width = 2+k%2
        layers = [[[[((14 if i == n-2 else 0)+gen.randrange(7), f, f)
                     for f in range(width)] for _ in range(2)]
                   for _ in range(width)] for i in range(n)]
        game = layers, [gen.randrange(5) for _ in range(width)], 0
        all_words = list(product(range(2), repeat=n))
        cases = [(m, [0, 1]) for m in range(2)]
        result = isolated_barrier(game, cases)
        assert result["certified"]
        times = [result["gap"]*i for i in range(n)]
        assert result["excess"] == direct(game, all_words, times)
    return 630


def main():
    report = dict(checked=audit(), profiles={})
    earlier = json.loads((ROOT/"launch/launch.json").read_bytes())["profiles"]
    for path in sorted(REPLAY.glob("*-?-?.json")):
        name = path.stem
        source = json.loads(path.read_bytes())
        game = transitions(name.split("-")[0], source["rows"], source["final_ns"])[:3]
        layers = game[0]
        n, bits = len(layers), len(layers[0][0]).bit_length()-1
        words = [(0,)*n]+[(0,)*i+(1 << b,)+(0,)*(n-1-i)
                          for i in range(n) for b in range(bits)]
        control = earlier[name]
        fast = control["first_ns"]//(n-1)
        slow = max(c for table in layers for row in table for m in row for c, _, _ in m)
        intervals = sorted({0, 1000, 10000, 30000, fast, slow//4, slow//2, slow, slow*2})
        values = {}
        for step in intervals:
            test = Deadlines(game, words, [i*step for i in range(n)])
            value = test.minimax()
            if step <= fast:
                points = control["cases"]["0"]["points"]
                assert min(step*j+r for j, r, _ in points) == value
            values[step] = value
        masks = range(1 << bits)
        complete = isolated_barrier(game, [(m, masks) for m in masks])
        # Only the unchanged prefix can have multiple continuations.
        bounded = isolated_barrier(game, [(0, [0]+[1 << j for j in range(bits)])])
        if bounded["certified"]:
            assert bounded["excess"] == values[slow] == values[2*slow]
        # A revealed subset partitions last masks by their observed bits.
        preview = {}
        for flags in masks:
            groups = {z & flags for z in masks}
            parts = [[z for z in masks if z & flags == group] for group in sorted(groups)]
            option = isolated_barrier(game, [(m, group) for m in masks for group in parts])
            assert option["certified"]
            preview[flags] = option["excess"]
        assert preview[0] == complete["excess"] and preview[max(masks)] == 0
        print(name, preview, flush=True)
        report["profiles"][name] = dict(words=len(words), fast=fast, slow=slow, results=values,
                                        unrestricted=complete, single_change=bounded, flags=preview)
        print(name, values, flush=True)
    assert len(report["profiles"]) == 8
    result = json.dumps(report, indent=2)+"\n"
    if len(sys.argv) > 1:
        assert Path(sys.argv[1]).read_text() == result
    else:
        Path("calendar.json").write_text(result)


if __name__ == "__main__":
    main()
