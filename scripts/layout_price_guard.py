"""Preserve an incumbent under every future veto and every fixed price table.

Test one replacement followed by the incumbent, then reapply the test
at the next step. This is a sufficient policy improvement procedure.
It does not optimize general adaptive policies.
"""
from functools import cache
from itertools import product
import json
from pathlib import Path
import sys

from layout_branches import profiles
from layout_lookahead import offline
from layout_portable import common, count, greatest, labeled
from layout_upgrade import compile_upgrade, fixed, simulate, units


class Prices:
    def __init__(self, game, table, plan):
        self.game = game
        self.table = table
        self.plan = plan
        self.initial = (0, game[2])
        self.move = cache(self.move)
        self.worst = cache(self.worst)

    def move(self, i, state, m):
        node, p = state
        entry = self.table.rows[node][m]
        if entry is None:
            return None
        k, nxt = entry
        layers, end, _ = self.game
        (price, f), = [(v, y) for v, y, j in layers[i][p][m] if j == k]
        if nxt is None:
            price += end[f]
        return price, (nxt, f)

    def worst(self, i, left, right):
        """Largest future difference using the same fallback decisions."""
        if i == len(self.plan):
            return 0
        values = []
        for m in {0, self.plan[i]}:
            step = self.move(i, left, m)
            before, t = self.move(i, right, m)
            if step is None:
                return None
            after, s = step
            future = self.worst(i+1, s, t)
            if future is None:
                return None
            values.append(after-before+future)
        return max(values)

    def gain(self, i, state, m):
        candidate = self.move(i, state, m)
        if candidate is None:
            return None
        after, s = candidate
        before, t = self.move(i, state, self.plan[i])
        extra = self.worst(i+1, s, t)
        return None if extra is None else before-after-extra


def improve(profiles, plan, allowed):
    """Compile the two choices at each reachable joint state."""
    root = tuple(t.initial for t in profiles)
    queue = [(0, root)]
    index = {queue[0]: 0}
    out = []
    for i, current in queue:
        candidates = []
        for m in allowed:
            if plan[i] & ~m:
                continue
            gains = [t.gain(i, state, m) for t, state in zip(profiles, current, strict=True)]
            if None not in gains and min(gains) >= 0:
                candidates.append((min(gains), sum(gains), units(m), m))
        best = max(candidates)[-1]
        row = []
        for m in (0, best):
            target = None
            if i+1 < len(plan):
                dest = tuple(t.move(i, s, m)[1] for t, s in zip(profiles, current, strict=True))
                key = (i+1, dest)
                if key not in index:
                    index[key] = len(queue)
                    queue.append(key)
                target = index[key]
            row.append((m, target))
        out.append(row)
    return out


def execute(program, votes):
    s = 0
    result = []
    for bit in votes:
        m, s = program[s][bit]
        result.append(m)
    assert s is None
    return tuple(result)


def compare(games, allowed):
    tables = [greatest(g)[0] for g in games]
    rows = common(tables)
    _, plan = fixed(rows, allowed)
    _, policy = compile_upgrade(rows, plan, allowed)
    profiles = [Prices(g, t, plan) for g, t in zip(games, tables, strict=True)]
    program = improve(profiles, plan, allowed)
    totals = [[0, 0, 0] for _ in games]
    failures = [0]*len(games)
    exposed = better = strict = 0
    worst = 0

    @cache
    def cost(word):
        return [offline(*g, word)[0] for g in games]

    for votes in product((0, 1), repeat=len(plan)):
        old = tuple(m*v for m, v in zip(plan, votes, strict=True))
        issued = execute(program, votes)
        extra = simulate(rows, policy, votes)
        assert all(not a & ~b for a, b in zip(old, issued, strict=True))
        assert all(not m or v for m, v in zip(issued, votes, strict=True))
        better += issued != old
        hit = False
        joint = True
        for j, (a, b, c) in enumerate(zip(cost(old), cost(issued), cost(extra), strict=True)):
            assert b <= a
            joint &= b < a
            hit |= c > a
            failures[j] += c > a
            worst = max(worst, c-a)
            totals[j][0] += a
            totals[j][1] += b
            totals[j][2] += c
        exposed += hit
        strict += joint
    cost.cache_clear()
    return dict(plan=plan, states=len(program), changed=better, strictly_cheaper=strict,
                workload_regressions=exposed, worst_price_increase=worst,
                regressions_by_table=failures, totals=totals, program=program)


def example(n):
    """Every transition exists. Preparing layout 1 is cheaper at block 1."""
    first = [[[(2, 0, 0), (3, 1, 1)], [(2, 0, 2), (1, 1, 3)]]]*2
    tail = [
        [[(2, 0, 0), (5, 1, 1)], [(4, 0, 2), (3, 1, 3)]],
        [[(5, 0, 0), (2, 1, 1)], [(4, 0, 2), (1, 1, 3)]],
    ]
    game = ([first]+[tail]*(n-1), (0, 0), 0)
    table, size = greatest(game)
    rows = common([table])
    assert size == count(rows) == 1+2**(n-1)
    _, plan = fixed(rows, (0, 1))
    assert plan == (1,)+(0,)*(n-1)
    policy = improve([Prices(game, table, plan)], plan, (0, 1))
    total = 0
    for votes in product((0, 1), repeat=n):
        word = execute(policy, votes)
        assert word == (votes if votes[0] else (0,)*n)
        total += sum(word)
        assert offline(*game, word)[0] == 2*n-sum(word)
    assert 4*total == (n+1)*2**n


def run():
    for n in range(2, 11):
        example(n)
    base, extra = profiles()
    all_games = {**base, **extra, **labeled()}
    games = list(all_games.values())
    result = {}
    for key, group in (("primary", games[-2:]), ("full", games)):
        for mode, allowed in (("block", (0, 7)), ("mixed", range(8))):
            row = compare(group, allowed)
            gains = [round(100*(a-b)/a, 3) for a, b, _ in row["totals"]]
            print(key, mode, row["states"], row["changed"], row["strictly_cheaper"],
                  row["workload_regressions"], row["worst_price_increase"],
                  min(gains), max(gains), flush=True)
            result[key+"_"+mode] = row
    return dict(profiles=list(all_games), results=result)


if __name__ == "__main__":
    text = json.dumps(run(), indent=2)+"\n"
    if len(sys.argv) > 1:
        assert Path(sys.argv[1]).read_text() == text
    else:
        Path("price-check.json").write_text(text)
