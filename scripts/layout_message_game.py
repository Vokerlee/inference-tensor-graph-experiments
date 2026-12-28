"""Exact bounded-regret decision game for an initial message of fixed size.

At each observed prefix retain each message's accumulated reduced cost
and its current layout. A path above budget can no longer win. A dispatcher
sees the symbol and routes each live path once. The upstream encoder may
choose any message still within budget at the end of the word.
"""

from collections import Counter
from functools import lru_cache
from itertools import product
import json
from pathlib import Path
from time import monotonic

from layout_advice import Advice
from layout_advice_test import REPLAY
from layout_lookahead import transitions
from layout_message_loss import prices, relax


def fits(pool, need):
    x, y = map(len, pool)
    return x >= need.left and y >= need.right and x + y >= need.total


def allocations(pool, edges, budget, need):
    """Split identical paths by counts. Discard only if no move survives."""
    groups = []
    for p, paths in enumerate(pool):
        for loss, count in Counter(paths).items():
            allowed = [(f, loss+edges[p, f][0]) for f in (0, 1)
                       if (p, f) in edges and loss+edges[p, f][0] <= budget]
            if len(allowed) == 1:
                f, value = allowed[0]
                groups.append([((value,)*count, ()) if f == 0 else ((), (value,)*count)])
            if len(allowed) == 2:
                groups.append([((allowed[0][1],)*r, (allowed[1][1],)*(count-r))
                               for r in range(count+1)])
    for parts in product(*groups):
        x = tuple(sorted(c for a, _ in parts for c in a))
        y = tuple(sorted(c for _, b in parts for c in b))
        if fits((x, y), need):
            yield x, y


def prune(levels, budget):
    """For the same successor keep only componentwise harder requests."""
    for layer in levels:
        for u, row in layer.items():
            kept = []
            for v, edges in row:
                valid = {k: c for k, (c, _) in edges.items() if c <= budget}
                def harder(a, b):
                    return all(k in b and c >= b[k] for k, c in a.items())
                if any(v == w and harder(prev, valid) for w, _, prev in kept):
                    continue
                kept = [it for it in kept if it[0] != v or not harder(valid, it[2])]
                kept.append((v, edges, valid))
            layer[u] = [(v, edges) for v, edges, valid in kept]


def feasible(game, messages, budget, *, until=None):
    exact = Advice(game)
    relaxed = Advice(game)
    levels, final = prices(game, exact)
    relax(relaxed, (levels, final), [budget]*(len(levels)+1))
    prune(levels, budget)
    steps = 0

    @lru_cache(maxsize=60000)
    def visit(i, u, pool):
        nonlocal steps
        steps += 1
        if until is not None and steps % 128 == 0 and monotonic() >= until:
            raise TimeoutError
        if not fits(pool, relaxed.needs[i][u]):
            return False
        if fits(pool, exact.needs[i][u]):
            return True
        if i == len(levels):
            return any(x+final[u][p] <= budget for p in (0, 1) for x in pool[p])
        # Tight branches with few legal exits usually reject earliest.
        plan = []
        for v, edges in levels[i][u]:
            if fits(pool, exact.needs[i+1][v]) and all(
                    (p, p) in edges and edges[p, p][0] == 0
                    for p in (0, 1) if pool[p]):
                continue
            cost = [[edges[p, f][0] for f in (0, 1) if (p, f) in edges]
                    for p in (0, 1)]
            room = sum(sum(x+c <= budget for c in cost[p]) for p in (0, 1)
                       for x in pool[p])
            plan.append((room, v, edges))
        for _, v, edges in sorted(plan, key=lambda a: a[0]):
            need = relaxed.needs[i+1][v]
            choices = allocations(pool, edges, budget, need)
            target = exact.needs[i+1][v]
            def preference(pair):
                a, b = map(len, pair)
                return (max(0, target.left-a)+max(0, target.right-b),
                        -a-b, sum(map(sum, pair)))
            if not any(visit(i+1, v, new) for new in sorted(choices, key=preference)):
                return False
        return True

    pool = tuple((0,)*messages if p == exact.start else () for p in (0, 1))
    result = visit(0, exact.root, pool)
    visit.cache_clear()
    return result, steps


def solve(game, bits, low, high, seconds):
    stop = monotonic()+seconds
    trials = []
    left, right = low-1, high
    while right-left > 1:
        mid = right-1 if left == low-1 and not trials else (left+right)//2
        try:
            ok, visited = feasible(game, 2**bits, mid, until=stop)
        except TimeoutError:
            break
        trials.append([mid, ok, visited])
        if ok:
            right = mid
        else:
            left = mid
        if monotonic() >= stop:
            break
    print(bits, low, high, "->", left+1, right, len(trials), flush=True)
    return dict(bits=bits, lower=left+1, upper=right, trials=trials)


if __name__ == "__main__":
    initial = json.loads(Path("penalties.json").read_bytes())
    report = {}
    for name in ("axis-2-0", "axis-2-1"):
        data = json.loads((REPLAY/(name+".json")).read_bytes())
        game = transitions("axis", data["rows"], data["final_ns"])[:3]
        print(name, flush=True)
        report[name] = [solve(game, r["bits"], r["lower"], r["upper"], 10)
                        for r in initial[name] if r["bits"] < 6]
        Path("game.json").write_text(json.dumps(report, indent=2)+"\n")
