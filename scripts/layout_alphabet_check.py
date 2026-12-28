"""Check equal-width controls and the catalogue with the endpoint compiler."""

from collections import Counter
from itertools import combinations
import json

from layout_advice import Advice
from layout_advice_test import ROOT, optima
from layout_alphabets import panel, restrict
from layout_backlog import count
from layout_lookahead import compile_policy, transitions
from layout_message_windows import separation


def example(n):
    """Two legal binary alphabets on a *single* three-letter chain."""
    layers = []
    for i in range(1, n+1):
        block = []
        for p in (0, 1):
            reset = [(p, 0, 0)]
            free = [(0, 0, 0), (0, 1, 1)]
            test = [(1-p, 0, 0)]
            short = free if i % 2 else test
            long = free if i == 1 else test if i == n else [(0, p, p)]
            block.append([reset, short, long])
        layers.append(block)
    return layers, (0, 0), 0


def curve(game, expected_h, expected_m):
    assert max(count(*game)["peak"]) == expected_h
    policy = Advice(game)
    assert policy.count == expected_m
    witnesses = policy.witnesses()
    assert len(set(witnesses)) == expected_m
    costs = [optima(game, w)[1] for w in witnesses]
    if expected_m <= 64:
        for i, j in combinations(range(expected_m), 2):
            assert separation(witnesses[i], witnesses[j], costs[i], costs[j]) >= 0


def limits(table):
    full = sorted(table, key=len)[-1]
    for h in range(4):
        legal = [a for a in table
                 if a[0] == "0" and a[-1] == full[-1] and table[a]["peak"] <= h]
        if legal:
            size = max(map(len, legal))
            yield h, size, sorted(a for a in legal if len(a) == size)
        else:
            yield h, 0, []


def verify():
    for length in range(2, 17, 2):
        game = example(length)
        curve(restrict(game, (0, 1)), 1, 1 << (length//2))
        curve(restrict(game, (0, 2)), length-1, 2)
    archive = json.loads((ROOT/"alphabets.json").read_bytes())
    # Each tuple identifies a forbidden letter, the capture where it
    # fails beside mask 0, the forced exit cut and the differing block.
    cuts = {"later-axis-2-1": [("01", 5, 8)],
            "axis-2-0": [(pair, 7, 10) for pair in ("02", "04", "06")],
            "axis-2-1": [("07", 10, 12)]}
    common = {}
    totals = Counter()
    seen = set()
    for name, kind, item in panel():
        game = transitions(kind, item["rows"], item["final_ns"])[:3]
        rows = archive[name]
        seen.add(name)
        size = len(game[0][0][0])
        assert len(rows) == (1 << size)-1
        for key, row in rows.items():
            letters = tuple(map(int, key))
            assert letters == tuple(sorted(set(letters))) and max(letters) < size
            reduced = restrict(game, letters)
            assert Advice(reduced).count == row["messages"]
            assert (row["peak"] == 0) == (row["messages"] == 1)
            if len(letters) == 2:
                peak = row["peak"]
                assert compile_policy(*reduced, peak) is not None
                if peak:
                    assert compile_policy(*reduced, peak-1) is None
                    pair = [tuple(map(int, w)) for w in row["conflict"]]
                    assert all(set(w) <= set(letters) for w in pair)
                    forced = [optima(game, w)[1] for w in pair]
                    assert separation(*pair, *forced) == peak-1
                hist = count(*reduced)["peak"]
                assert row["histogram"] == {str(h): n for h, n in hist.items()}
                assert max(hist) == peak
            elif len(letters) > 2:
                assert max(count(*reduced)["peak"]) == row["peak"]
            totals[kind] += 1
        if kind == "axis":
            assert compile_policy(*restrict(game, (0, 3, 5, 7)), 2) is not None
            for key, cut, block in cuts.get(name, []):
                a, b = [tuple(map(int, x)) for x in rows[key]["conflict"]]
                assert [i+1 for i, (x, y) in enumerate(zip(a, b)) if x != y] == [block]
                f, g = (optima(game, w)[1][cut-1] for w in (a, b))
                assert f.isdisjoint(g)
                print("forced", name, key, cut, sorted(f), sorted(g), block)
            for key, value in rows.items():
                prev = common.setdefault(key, dict(peak=0))
                prev["peak"] = max(prev["peak"], value["peak"])
            for pair in ("02", "04", "07"):
                r = rows[pair]
                curve(restrict(game, tuple(map(int, pair))), r["peak"], r["messages"])
            print(name, "04", rows["04"]["peak"], "07", rows["07"]["peak"],
                  "1..7", rows["1234567"]["peak"])
    assert seen == archive.keys() and totals == {"mobile": 240, "axis": 4080}
    assert set(cuts) <= seen
    assert list(limits(common)) == [(0, 0, []), (1, 0, []), (2, 4, ["0357"]),
                                    (3, 8, ["01234567"])]
    print("Limits with 0 and 7", list(limits(common)))
    print("All repertoires", totals)


if __name__ == "__main__":
    verify()
