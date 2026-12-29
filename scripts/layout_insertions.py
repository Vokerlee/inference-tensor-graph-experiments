"""Spend optional approval tests anywhere between fixed binary commitments.

At mandatory positions execute the original mask on approval and zero
on veto. At optional positions either skip the test or use the supplied
mask on approval. After a change the two future vote streams may differ.
"""
from functools import cache

from layout_apply import natural
from layout_deploy import bind
from layout_portable import greatest
from layout_price_guard import Prices


def range_test(game, table, plan):
    """Minimum and maximum price of fixed-rule continuation, or infeasible."""
    prices = Prices(game, table, plan)

    @cache
    def interval(i, state):
        if i == len(plan):
            return 0, 0
        values = [branch(i, state, m) for m in {0, plan[i]}]
        if None in values:
            return None
        return min(lo for lo, _ in values), max(hi for _, hi in values)

    def branch(i, state, m):
        step = prices.move(i, state, m)
        if step is None:
            return None
        cost, nxt = step
        rest = interval(i+1, nxt)
        if rest is not None:
            return cost+rest[0], cost+rest[1]
        return None

    def eligible(i, state, offer):
        rival = branch(i, state, 0)
        changed = branch(i, state, offer)
        return changed is not None and changed[1] <= rival[0]

    if interval(0, prices.initial) is None:
        raise ValueError("the incumbent cannot serve all its votes")
    return prices, eligible


def compile_insertions(games, plan, mask, budget, veto=(), *, tables=None):
    """Compile the first eligible approval, then return to the fixed rule."""
    if not natural(budget) or not natural(mask) or not mask or not plan or not games:
        raise ValueError("expected a nonnegative test budget, nonzero mask and nonempty inputs")
    if any(not natural(m) for m in plan) or any(not natural(v) or not 1 <= v <= len(plan)
                                               or plan[v-1] for v in veto):
        raise ValueError("only optional offers can be protected")
    for layers, _, _ in games:
        if len(layers) != len(plan) or any(max(m, mask) >= len(t[0])
                                           for t, m in zip(layers, plan, strict=True)):
            raise ValueError("inconsistent chain length or alphabet")
    if tables is None:
        tables = [greatest(g)[0] for g in games]
    tests = [range_test(g, t, plan) for g, t in zip(games, tables, strict=True)]
    root = tuple(t.initial for t, _ in tests)
    signatures = {}

    def add(m, no, yes):
        return signatures.setdefault(((0, no), (m, yes)), len(signatures))

    @cache
    def fixed(i):
        if i == len(plan):
            return None
        tail = fixed(i+1)
        return add(plan[i], tail, tail)

    def advance(i, states, m):
        return tuple(t.move(i, s, m)[1] for (t, _), s in zip(tests, states, strict=True))

    def eligible(i, states):
        return i+1 not in veto and all(f(i, s, mask) for (_, f), s in zip(tests, states, strict=True))

    @cache
    def count(i, states):
        if i == len(plan):
            return (1,)

        no = count(i+1, advance(i, states, 0))
        if plan[i]:
            yes = count(i+1, advance(i, states, plan[i]))
            return tuple(a+b for a, b in zip(no, yes, strict=True))
        return (0,)+no if eligible(i, states) else no+(0,)

    @cache
    def visit(i, states, left):
        if i == len(plan) or not left:
            return fixed(i)

        nxt = advance(i, states, 0)
        if plan[i]:
            return add(plan[i], visit(i+1, nxt, left), visit(i+1, advance(i, states, plan[i]), left))
        if eligible(i, states):
            return add(mask, visit(i+1, nxt, left-1), fixed(i+1))
        tail = visit(i+1, nxt, left)
        return add(0, tail, tail)

    hist = count(0, root)
    offers = {j: v for j, v in enumerate(hist) if v}
    q = len(hist)-1
    changed = sum(v*((1 << q)-(1 << (q-min(budget, j)))) for j, v in offers.items())
    initial = visit(0, root, min(budget, q))
    program = [[(m, None if d is None else initial-d) for m, d in row]
               for row in reversed(signatures)]
    assert initial == len(signatures)-1
    report = dict(offers=offers, tests_for_full_coverage=max(offers), changed=changed,
                  streams=1 << len(plan), reference_states=count.cache_info().currsize,
                  policy_states=len(program))
    return report, [bind(t, program) for t in tables]
