"""Identify every veto stream on which a safe first change is possible.

Inputs arrive one approval bit at a time. A veto forces mask zero.
For an approval the new mask must contain the incumbent mask. At the end
of every possible stream and on every fixed profile, the minimum price of
the new word must not exceed the old price. Both words must be executable
immediately at their respective offline optima.
"""
from functools import cache
from itertools import product
import json
from pathlib import Path
import sys

from layout_branches import profiles
from layout_lookahead import offline
from layout_portable import common, greatest, labeled
from layout_price_guard import execute
from layout_upgrade import fixed, units


def synthesize(games, rows, plan, allowed, *, ceiling=None):
    n = len(plan)
    rules = {}

    @cache
    def costs(word):
        return tuple(offline(*g, word)[0] for g in games)

    @cache
    def feasible(new, ref, state):
        """One successful proper change covers every continuation."""
        i = len(new)
        if state is None:
            return False
        suffix = (0,)*(n-i)
        if new != ref:
            cap = costs(ref+suffix) if ceiling is None else ceiling(new, ref)
            if any(a > b for a, b in zip(costs(new+suffix), cap, strict=True)):
                return False
        if i == n:
            assert state == 0
            return True

        # A veto is forced. Failure there already disproves viability.
        left = new+(0,), ref+(0,), rows[state][0]
        if not feasible(*left):
            return False
        candidates = [m for m in allowed if not plan[i] & ~m and rows[state][m] is not None]
        # While the histories coincide try every proper change before the
        # incumbent. Once they differ, any viable continuation suffices.
        order = sorted(candidates, key=lambda x: (units(x), x), reverse=True)
        for m in order:
            right = new+(m,), ref+(plan[i],), rows[state][m]
            if feasible(*right):
                rules[new, ref, state] = (left, m, right)
                return True
        return False

    root = (), (), len(rows)-1
    assert feasible(*root)
    signatures = {}

    @cache
    def minimize(key):
        if len(key[0]) == n:
            return None
        left, m, right = rules[key]
        row = ((0, minimize(left)), (m, minimize(right)))
        return signatures.setdefault(row, len(signatures))

    initial = minimize(root)
    assert initial == len(signatures)-1
    program = [[(m, None if d is None else initial-d) for m, d in row]
               for row in reversed(signatures)]
    work = feasible.cache_info().currsize
    costs.cache_clear()
    feasible.cache_clear()
    minimize.cache_clear()
    return program, work


def count_plans(rows, allowed):
    """Count legal fixed incumbents and ties for maximum INT8 work."""
    @cache
    def visit(states):
        if states == (0,):
            return 1, 0, 1
        counts = []
        for m in allowed:
            next_set = {rows[s][a] for s in states for a in (0, m)}
            if None in next_set:
                continue
            total, best, ties = visit(tuple(sorted(next_set)))
            counts.append((total, best+units(m), ties))
        top = max(x[1] for x in counts)
        return sum(x[0] for x in counts), top, sum(t for _, v, t in counts if v == top)

    result = visit((len(rows)-1,))
    visit.cache_clear()
    return result


def verify(games, rows, plan, allowed, program):
    """Exhaustively check outputs, prices and a first-change upper bound."""
    n = len(plan)

    @cache
    def costs(word):
        return tuple(offline(*g, word)[0] for g in games)

    @cache
    def candidate(prefix):
        s = len(rows)-1
        for m in prefix:
            s = rows[s][m]
        i = len(prefix)
        suffix = (0,)*(n-i-1)
        old = costs(prefix+(plan[i],)+suffix)
        for m in allowed:
            if m == plan[i] or plan[i] & ~m or rows[s][m] is None:
                continue
            new = costs(prefix+(m,)+suffix)
            if all(a <= b for a, b in zip(new, old, strict=True)):
                return True
        return False

    total = [[0, 0] for _ in games]
    changed = strict = upper = 0
    for votes in product((0, 1), repeat=n):
        old = tuple(m*v for m, v in zip(plan, votes, strict=True))
        issued = execute(program, votes)
        possible = any(v and candidate(old[:i]) for i, v in enumerate(votes))
        upper += possible
        assert possible or issued == old
        s = len(rows)-1
        for x, y, v in zip(issued, old, votes, strict=True):
            assert not y & ~x and (v or not x) and x in allowed
            s = rows[s][x]
            assert s is not None
        assert s == 0
        changed += issued != old
        all_lower = True
        for j, (a, b) in enumerate(zip(costs(old), costs(issued), strict=True)):
            assert b <= a
            all_lower &= b < a
            total[j][0] += a
            total[j][1] += b
        strict += all_lower
    costs.cache_clear()
    candidate.cache_clear()
    return dict(changed=changed, strict=strict, immediate_upper=upper, totals=total)


def run():
    base, extra = profiles()
    all_games = {**base, **extra, **labeled()}
    games = list(all_games.values())
    tables = [greatest(g)[0] for g in games]
    out = {}
    for key, group, menus in (("primary", games[-2:], tables[-2:]), ("full", games, tables)):
        rows = common(menus)
        for mode, allowed in (("block", (0, 7)), ("mixed", range(8))):
            work, plan = fixed(rows, allowed)
            total, maximum, ties = count_plans(rows, allowed)
            assert maximum == work
            program, visits = synthesize(group, rows, plan, allowed)
            result = verify(group, rows, plan, allowed, program)
            changes = [round(100*(a-b)/a, 3) for a, b in result["totals"]]
            print(key, mode, total, ties, "states", visits, len(program),
                  result["changed"], result["strict"], result["immediate_upper"],
                  min(changes), max(changes), flush=True)
            out[key+"_"+mode] = dict(plan=plan, incumbents=total, ties=ties,
                                      visits=visits, program=program, **result)
    return dict(profiles=list(all_games), results=out)


if __name__ == "__main__":
    text = json.dumps(run(), indent=2)+"\n"
    if len(sys.argv) > 1:
        assert Path(sys.argv[1]).read_text() == text
    else:
        Path("dominance.json").write_text(text)
