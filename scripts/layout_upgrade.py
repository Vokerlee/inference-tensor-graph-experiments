"""Preserve an independent INT8 schedule under every sequence of FP32 vetoes.

Bit 0 requests the token product, bits 1 and 2 the channel products.
Weights below count ResMLP MACs divided by 4 * 196 * 384.
"""
from functools import cache
from itertools import product
import json
from pathlib import Path
import sys

from layout_branches import profiles
from layout_portable import common, greatest, labeled


def units(m):
    return 49*(m & 1)+384*(m >> 1).bit_count()


def fixed(rows, allowed):
    """Offer either 0 or a fixed mask at each block. Maximize total MAC units."""
    @cache
    def best(states):
        if states == (0,):
            return 0, ()
        assert 0 not in states
        choices = []
        for m in allowed:
            next_set = {rows[s][a] for s in states for a in (0, m)}
            if None not in next_set:
                size, tail = best(tuple(sorted(next_set)))
                choices.append((units(m)+size, (m,)+tail))
        return max(choices)

    size, plan = best((len(rows)-1,))
    best.cache_clear()
    return size, plan


def compile_upgrade(rows, plan, allowed):
    """Maximize sum over binary veto streams subject to pointwise inclusion."""
    policy = {}

    @cache
    def visit(s, i):
        if i == len(plan):
            assert s == 0
            return 0
        zero = visit(rows[s][0], i+1)
        if zero is None:
            return None
        candidates = []
        for m in allowed:
            if plan[i] & ~m or rows[s][m] is None:
                continue
            future = visit(rows[s][m], i+1)
            if future is not None:
                value = (units(m) << (len(plan)-i-1))+future
                candidates.append((value, units(m), m))
        if not candidates:
            return None
        best, _, m = max(candidates)
        policy[s] = m
        return zero+best

    value = visit(len(rows)-1, 0)
    assert value is not None
    visit.cache_clear()
    return value, policy


def simulate(rows, policy, votes):
    s = len(rows)-1
    word = []
    for vote in votes:
        m = policy[s] if vote else 0
        word.append(m)
        s = rows[s][m]
        if s is None:
            return None
    assert s == 0
    return tuple(word)


def evidence(rows, allowed):
    base, plan = fixed(rows, allowed)
    value, policy = compile_upgrade(rows, plan, allowed)
    greedy = {s: max((m for m in allowed if row[m] is not None), key=lambda m: (units(m), m))
              for s, row in enumerate(rows) if s}
    changes = []
    breaks = 0
    for votes in product((0, 1), repeat=len(plan)):
        old = tuple(m*v for m, v in zip(plan, votes, strict=True))
        issued = simulate(rows, policy, votes)
        assert all(not a & ~b for a, b in zip(old, issued, strict=True))
        assert all(v or m == 0 for v, m in zip(votes, issued, strict=True))
        extra = sum(map(units, issued))-sum(map(units, old))
        changes.append(extra)
        cheap = simulate(rows, greedy, votes)
        breaks += any(a & ~b for a, b in zip(old, cheap, strict=True))
    assert min(changes) == 0
    assert value == sum(changes)+base*(1 << (len(plan)-1))
    return dict(plan=plan, fixed=base, extra=sum(changes), best=max(changes),
                improved=sum(x > 0 for x in changes), greedy_breaks=breaks,
                issued=[policy.get(s) for s in range(len(rows))])


def run():
    base, extra = profiles()
    tables = [greatest(game)[0] for game in {**base, **extra, **labeled()}.values()]
    result = {}
    for name, group in (("primary", tables[-2:]), ("labeled", tables[-4:]),
                        ("old", tables[:16]), ("full", tables)):
        rows = common(group)
        result[name] = {}
        for case, allowed in (("block", (0, 7)), ("partial", range(8))):
            row = evidence(rows, allowed)
            result[name][case] = row
            print(name, case, *(x for k, x in row.items() if k != "issued"))
    return result


if __name__ == "__main__":
    text = json.dumps(run(), indent=2)+"\n"
    if len(sys.argv) > 1:
        assert Path(sys.argv[1]).read_text() == text
    else:
        Path("upgrade.json").write_text(text)
