"""Initial message versus a fixed preview window, with explicit word witnesses."""

from functools import cache
from itertools import combinations, product
import json
from pathlib import Path
import sys

from layout_advice import Advice, demand, divide
from layout_advice_test import REPLAY, optima
from layout_lookahead import transitions


class Window:
    """A state has observed a queue of requests beyond its last decision."""

    def __init__(self, base, delay):
        self.base = base
        self.n = len(base.steps)
        self.delay = delay
        self.start = (0, base.root, ())
        self.needs = cache(self._need)
        self.count = self.needs(*self.start).total

    def children(self, i, u, queue):
        first = i + len(queue)
        end = min(i + self.delay + 1, self.n)
        sizes = [len(next(iter(self.base.steps[t].values()))) for t in range(first, end)]
        for letters in product(*(range(n) for n in sizes)):
            known = queue + letters
            symbol = known[0]
            v, parents, _ = self.base.steps[i][u][symbol]
            yield symbol, (i+1, v, known[1:]), parents

    def _need(self, i, u, queue):
        if i == self.n:
            return self.base.needs[i][u]
        return demand((parents, self.needs(*child))
                      for _, child, parents in self.children(i, u, queue))

    def clique(self, state, side=None):
        """Return suffixes, optionally all forcing one particular layout."""
        if state[0] == self.n:
            return [()]
        req = self.needs(*state)
        if side is None and req.left+req.right == req.total:
            return [w for p, k in enumerate((req.left, req.right))
                    if k for w in self.clique(state, p)]
        size = req.total if side is None else (req.left, req.right)[side]
        for symbol, child, (a, b) in self.children(*state):
            q = self.needs(*child)
            if side is None:
                choices = [(None, q.total, True)]
            else:
                bit = 1 << side
                choices = [(None, q.total, a | b == bit), (0, q.left, a == bit),
                           (1, q.right, b == bit)]
            for f, n, applicable in choices:
                if n == size and applicable:
                    return [(symbol,) + w for w in self.clique(child, f)]
        raise AssertionError("unattained bound")

    def verify_flow(self):
        initial = tuple(self.count if p == self.base.start else 0 for p in (0, 1))
        live = {(self.start, initial): 1}
        for _ in range(self.n):
            following = {}
            for (state, pool), count in live.items():
                for _, child, parents in self.children(*state):
                    need = self.needs(*child)
                    left, right = pool
                    # A second check uses only counts, independent of the allocation.
                    assert left >= need.left * (parents[0] == 1) + need.right * (parents[1] == 1)
                    assert right >= need.left * (parents[0] == 2) + need.right * (parents[1] == 2)
                    target, flow = divide(pool, parents, need)
                    assert sum(target) == need.total
                    assert target[0] >= need.left and target[1] >= need.right
                    for p in (0, 1):
                        assert sum(flow[p]) <= pool[p]
                        for f in (0, 1):
                            if flow[p][f]:
                                assert parents[f] & (1 << p)
                    key = child, target
                    following[key] = following.get(key, 0) + count
            live = following
        return sum(live.values())


def separation(a, b, x, y):
    common = next(i for i, (s, t) in enumerate(zip(a, b)) if s != t)
    return max((common-i-1 for i in range(common) if x[i].isdisjoint(y[i])), default=-1)


def profile(game, h):
    base = Advice(game)
    curve = []
    for delay in range(h+1):
        window = Window(base, delay)
        if not delay:
            assert window.count == base.count
        words = window.clique(window.start)
        assert len(set(words)) == len(words) == window.count
        forced = [optima(game, w)[1] for w in words]
        assert all(separation(words[i], words[j], forced[i], forced[j]) >= delay
                   for i, j in combinations(range(len(words)), 2))
        n = window.verify_flow()
        assert n == 1 << (36 if len(game[0]) == 12 else 32)
        curve.append(dict(delay=delay, messages=len(words), bits=(len(words)-1).bit_length(),
                          witnesses=["".join(map(str, w)) for w in words]))
        window.needs.cache_clear()
        if len(words) == 1:
            break
    assert curve[-1]["messages"] == 1
    return curve


def run():
    report = {}
    for path in sorted(REPLAY.glob("*-?-?.json")):
        data = json.loads(path.read_bytes())
        name = path.stem
        game = transitions(name.split("-")[0], data["rows"], data["final_ns"])[:3]
        report[name] = profile(game, 3)
        print(name, [(r["messages"], r["bits"]) for r in report[name]])
    assert len(report) == 8
    if len(sys.argv) > 1:
        assert json.loads(Path(sys.argv[1]).read_bytes()) == report
    else:
        Path("windows.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    run()
