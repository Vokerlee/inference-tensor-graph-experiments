"""Separate systematic precision flags plus an arbitrary hint from joint coding.

Choose one early raw bit and one later bit. On a certified pair the three
words need three different hint values if both bits miss their cuts.
The actual positions of all other raw bits are irrelevant.
"""

from functools import cache
from itertools import product
import json
from pathlib import Path
import sys

from layout_advice_test import REPLAY, optima
from layout_lookahead import transitions


CONFIG = {"axis-2-0": (2, 6), "axis-2-1": (1, 10)}


def prices(name):
    data = json.loads((REPLAY/(name+".json")).read_bytes())
    return transitions("axis", data["rows"], data["final_ns"])[:3]


def flip(word, bit):
    i, j = divmod(bit, 3)
    return word[:i]+(word[i] ^ (1 << j),)+word[i+1:]


def discover(name):
    """Propose splices of two existing opposite-exit pairs."""
    first, second = CONFIG[name]
    root = REPLAY.parent.parent/"2026-12-28-layout-dispatch/advance"
    witnesses = json.loads((root/"advance.json").read_bytes())[name]["witnesses"]
    by_cut = {i: {} for i in (first, second)}
    for item in witnesses:
        if item["cut"] in by_cut and len(item["bits"]) == 1:
            bit, = item["bits"]
            by_cut[item["cut"]][bit] = list(map(tuple, item["words"]))
    game = prices(name)

    @cache
    def exits(w):
        return optima(game, w)[1]

    def valid(w, a, b):
        other, later = flip(w, a), flip(w, b)
        p, q = exits(w)[first-1], exits(later)[first-1]
        return ((p | q).isdisjoint(exits(other)[first-1]) and
                exits(w)[second-1].isdisjoint(exits(later)[second-1]))

    def candidates(a, b):
        for x, y in product(by_cut[first][a], by_cut[second][b]):
            for k in range(a//3+1, b//3+1):
                yield x[:k]+y[k:]
                # Insert one request between the two decisions.
                if k < b//3:
                    for m in range(8):
                        yield x[:k]+(m,)+y[k+1:]

    triples = []
    for a, b in product(by_cut[first], by_cut[second]):
        for w in candidates(a, b):
            if valid(w, a, b):
                triples.append([a, b, "".join(map(str, w))])
                break
    return triples


def verify(name, triples):
    game = prices(name)
    i, j = CONFIG[name]
    neighbors = {}
    for a, b, word in triples:
        assert 3*i <= a < 3*j <= b < 36
        assert len(word) == 12 and set(word) <= set("01234567")
        w = tuple(map(int, word))
        x, y, z = (optima(game, v)[1] for v in (w, flip(w, a), flip(w, b)))
        assert x[i-1].isdisjoint(y[i-1]) and z[i-1].isdisjoint(y[i-1])
        assert x[j-1].isdisjoint(z[j-1])
        neighbors.setdefault(a, set()).add(b)

    # With r bits initially, at most r-3 extra raw flags fit before
    # cut i. Thus some a with more than r-4 later partners is absent.
    # This forces the one hint by i and leaves at most r-4 flags by j.
    degrees = {a: len(bs) for a, bs in neighbors.items()}
    lower = max(r+1 for r in range(3, 13) if sum(n > r-4 for n in degrees.values()) > r-3)
    print(name, i, j, "verified", len(triples), degrees, "first packet >=", lower, flush=True)
    return lower


if __name__ == "__main__":
    if len(sys.argv) > 1:
        records = json.loads(Path(sys.argv[1]).read_bytes())
    else:
        records = {name: discover(name) for name in CONFIG}
        Path("triangles.json").write_text(json.dumps(records, indent=2)+"\n")
    for profile in CONFIG:
        verify(profile, records[profile])
