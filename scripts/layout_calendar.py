"""Minimax excess finish time with exogenous requests and serial execution."""

from functools import cache
from math import inf


def optimum(game, word, releases):
    """The oracle knows the word but must respect every physical release."""
    layers, end, start = game
    free = {start: 0}
    for table, symbol, ready in zip(layers, word, releases, strict=True):
        following = {}
        for layout, before in free.items():
            for price, out, _ in table[layout][symbol]:
                value = max(ready, before)+price
                following[out] = min(following.get(out, inf), value)
        free = following
    return min(t+end[p] for p, t in free.items())


class Deadlines:
    """A trie of legal words. No assumptions on ties or the number of layouts."""

    def __init__(self, game, words, releases):
        self.layers, self.end, self.start = game
        self.n = len(self.layers)
        self.releases = tuple(releases)
        assert self.n == len(self.releases) and self.releases[0] == 0
        assert list(releases) == sorted(releases)
        self.targets = {}
        self.children = {}
        for word in words:
            word = tuple(word)
            assert len(word) == self.n
            self.targets[word] = optimum(game, word, self.releases)
            for k in range(self.n):
                self.children.setdefault(word[:k], set()).add(word[:k+1])
        assert self.targets

    def latest(self, excess):
        """Return the latest guaranteed start. A negative infinity means impossible."""
        @cache
        def visit(i, layout, prefix):
            k = len(prefix)
            if i == self.n:
                limit = self.targets[prefix]+excess-self.end[layout]
            else:
                limit = -inf
                if k < self.n:
                    # Each child's finite threshold already covers its release.
                    limit = min(visit(i, layout, v) for v in self.children[prefix])
                if i < k:
                    for duration, out, _ in self.layers[i][layout][prefix[i]]:
                        limit = max(limit, visit(i+1, out, prefix)-duration)
            return limit if k == 0 or limit >= self.releases[k-1] else -inf

        answer = visit(0, self.start, ())
        visit.cache_clear()
        return answer

    def minimax(self):
        # Waiting for the last request and then replaying an oracle path
        # can lose at most the entire interval to the last release.
        if self.latest(0) >= 0:
            return 0
        low, high = 0, self.releases[-1]
        assert high > 0 and self.latest(high) >= 0
        while high-low > 1:
            mid = (low+high)//2
            if self.latest(mid) >= 0:
                high = mid
            else:
                low = mid
        return high


def isolated_barrier(game, suffixes):
    """For gaps covering each block, price only the last layout decision.

    A prefix type gives its penultimate mask and the possible final
    masks. The penultimate exit set must not depend on the input layout.
    If waiting for the last release costs at least the displayed bound,
    no other timing decision can improve it.
    """
    layers, end, _ = game
    before, last = layers[-2:]
    gap = max(c for table in layers[:-1] for row in table for m in row for c, _, _ in m)
    best = None
    for m, letters in suffixes:
        exits = sorted({f for _, f, _ in before[0][m]})
        assert all(sorted({f for _, f, _ in row[m]}) == exits for row in before)
        pay = min(c for row in before for c, _, _ in row[m])
        regret = {}
        for z in letters:
            costs = {p: min(c+end[f] for c, f, _ in last[p][z]) for p in exits}
            regret[z] = {p: value-min(costs.values()) for p, value in costs.items()}
        worst = {p: max((row[p], z) for z, row in regret.items()) for p in exits}
        loss, choice = min((v, p) for p, (v, _) in worst.items())
        # If loss <= pay this is an equality. Otherwise it is an upper
        # bound and the cost of deferring the penultimate launch may matter.
        witness = dict(penultimate=m, excess=loss, exit=choice, waiting_floor=pay,
                       opposing={p: dict(symbol=z, extra=v) for p, (v, z) in worst.items()})
        if best is None or loss > best["excess"]:
            best = witness
    return dict(gap=gap, certified=best["waiting_floor"] >= best["excess"], **best)
