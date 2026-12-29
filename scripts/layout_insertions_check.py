"""Audit paid tests between commitments by separate enumeration of continuations."""
from collections import Counter
from functools import cache
from itertools import product
import json
from pathlib import Path

from layout_apply import configuration
from layout_insertions import compile_insertions
from layout_lookahead import evaluate, offline
from layout_portable import common, greatest
from layout_tail import accepts
from layout_tail_check import cohort, execute, incumbent


def words(plan):
    return product(*[(0, m) if m else (0,) for m in plan])


def brute(games, plan, allowed, budget):
    """Optimize all policies, including those continuing after the first change."""
    n = len(plan)

    @cache
    def prices(word):
        return tuple(offline(*g, word)[0] for g in games)

    @cache
    def optimum(issued, ceiling, left):
        i = len(issued)
        if i == n:
            if ceiling is None:
                return 0
            return 1 if all(a <= b for a, b in zip(prices(issued), ceiling, strict=True)) else -1

        def next_value(m, paid):
            word = issued+(m,)
            if not accepts_prefix(allowed, word):
                return -1
            limit = ceiling
            if not plan[i] and m and limit is None:
                rivals = [prices(issued+(0,)+tail) for tail in words(plan[i+1:])]
                limit = tuple(map(min, zip(*rivals, strict=True)))
            return optimum(word, limit, left-paid)

        # A partial strategy counts only if it can serve both next votes.
        veto = next_value(0, 0)
        if veto < 0:
            return -1
        if plan[i]:
            approval = next_value(plan[i], 0)
            return -1 if approval < 0 else approval+veto
        skip = 2*veto
        if not left:
            return skip
        a, b = next_value(0, 1), next_value(1, 1)
        return skip if min(a, b) < 0 else max(skip, a+b)

    return optimum((), None, budget)


def accepts_prefix(rows, word):
    state = len(rows)-1
    for m in word:
        state = rows[state][m]
        if state is None:
            return False
    return True


def short_cases():
    data = json.loads(Path("docs/layout-prices.json").read_bytes())["profiles"]["demo"]
    a = configuration(data, 2)
    assert compile_insertions([a], [0, 1], 1, 1)[0]["changed"] == 0
    data["layers"][0][0][-1] = 5
    data["layers"][0][1][-1] = 0
    b = configuration(data, 2)
    assert compile_insertions([b], [0, 1], 1, 1)[0]["changed"] == 2

    # Deterministic exits and different costs in each layout. All words
    # are recoverable. The two profiles can disagree on the best insertion.
    def sample(k, n):
        layers = [[[[((i*k+4*p+9*a)%11, (p+i+a)%2, a)] for a in range(2)]
                   for p in range(2)] for i in range(n)]
        return layers, (0, k), 0

    cases = 0
    for n in range(1, 7):
        x, y = sample(3, n), sample(5, n)
        for group in ([x], [y], [x, y]):
            tables = [greatest(game)[0] for game in group]
            rows = common(tables)
            for plan in product((0, 1), repeat=n):
                for cap in range(plan.count(0)+1):
                    result, _ = compile_insertions(group, plan, 1, cap, tables=tables)
                    assert result["changed"] == brute(group, plan, rows, cap)
                    cases += 1
    print("full policy enumeration", cases)


def survey(games):
    n = 12
    tables = [greatest(g)[0] for g in games]
    menus = common(tables)

    @cache
    def price(word):
        return tuple(offline(*g, word)[0] for g in games)

    def verify(plan):
        options = [i for i in range(n) if not plan[i]]
        cut = max((i+1 for i, m in enumerate(plan) if m), default=0)
        hist, tail = Counter(), Counter()
        # For each possible first change, pair all suffixes of the
        # two programs independently. Keep the shared prefix fixed.
        @cache
        def admitted(i, prefix):
            ceiling = [price(prefix+(0,)+z) for z in words(plan[i+1:])]
            limit = tuple(map(min, zip(*ceiling, strict=True)))
            for rest in words(plan[i+1:]):
                word = prefix+(7,)+rest
                if not accepts(menus, word) or any(
                        a > b for a, b in zip(price(word), limit, strict=True)):
                    return False
            return True

        for ref in words(plan):
            sites = [i for i in options if admitted(i, ref[:i])]
            hist[len(sites)] += 1
            tail[sum(i >= cut for i in sites)] += 1

        def changed(counts, r):
            q = len(options)
            return sum(f*((1 << q)-(1 << (q-min(r, k)))) for k, f in counts.items())

        many, _ = compile_insertions(games, plan, 7, n, tables=tables)
        assert hist == many["offers"] and changed(hist, n) == many["changed"]
        one, _ = compile_insertions(games, plan, 7, 1, tables=tables)
        assert changed(hist, 1) == one["changed"]
        return many, changed(tail, n), one

    eligible = 0
    gains = []
    sizes = Counter()
    best = None
    for plan in product((0, 7), repeat=n):
        if not all(accepts(menus, ref) for ref in words(plan)):
            continue
        many, suffix, one = verify(plan)
        eligible += 1
        sizes[many["tests_for_full_coverage"]] += 1
        assert many["changed"] >= suffix
        if many["changed"] > suffix:
            gains.append(many["changed"]-suffix)
        if best is None or many["changed"]-suffix > best[0]:
            best = many["changed"]-suffix, plan, suffix, many, one
    assert eligible == {2: 256, 24: 4}[len(games)]
    print("insertions", len(games), eligible, "gains", len(gains),
          "tests", sorted(sizes.items()), "largest", best)
    print("changed before last possible", len(games), sum(gains))

    if len(games) == 24:
        plan = incumbent()
        stats, blobs = compile_insertions(games, plan, 7, 1, [12], tables=tables)
        assert stats["changed"] == 1024 and stats["tests_for_full_coverage"] == 1
        for bits in product((0, 1), repeat=n):
            ref = tuple(a*m for a, m in zip(bits, plan, strict=True))
            expected = ref[:6]+(bits[5]*bits[6]*7,)+ref[7:]
            for game, blob, maximum in zip(games, blobs, price(ref), strict=True):
                issued, kernels, count = execute(blob, bits)
                assert issued == expected and count == 2+bits[5]
                assert evaluate(*game, issued, kernels) <= maximum
        print("common fixed schedule", stats)


def check():
    short_cases()
    games = list(cohort().values())
    for group in (games[-2:], games):
        survey(group)


if __name__ == "__main__":
    check()
