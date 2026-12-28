"""Verify the largest immediately executable languages for fixed prices.

A recovery request means remaining in FP32 for the rest of the chain.
After each admitted prefix, including the empty prefix, a controller
with recovery enabled must admit that suffix. It cannot change the path
already issued. The controller may depend on the profile known at startup.
"""

from functools import cache
from itertools import product
import json
from pathlib import Path
import random
import sys

from layout_branches import audit, profiles, solve
from layout_cuts import extend, normalize
from layout_switching import pool


def tight(table, prices, p, m):
    """Propagate prefix costs, retaining only shortest transitions from p."""
    nxt = extend(table, prices, m)
    good = {f for c, f, _ in table[p][m] if prices[p]+c == nxt[f]}
    return normalize(nxt), good


def forward(game, rescue):
    layers, end, start = game
    zero = [end]
    for layer in reversed(layers):
        zero.append(tuple(extend(layer, zero[-1], 0, backward=True)))
    zero.reverse()
    width = len(layers[0][0])

    @cache
    def visit(i, u, p, mandatory=()):
        values = [None if price is None else price+tail
                  for price, tail in zip(u, zero[i], strict=True)]
        ok = values[p] == min(v for v in values if v is not None)
        if i == len(layers):
            return (int(ok),)*3
        if rescue and not ok:
            return 0, 0, 0
        largest = smallest = union = 0
        for m in range(width):
            nxt, good = tight(layers[i], u, p, m)
            need = (m,) if m in mandatory else ()
            options = [visit(i+1, nxt, f, need) for f in good]
            sizes = [item[0] for item in options if item[0]]
            if not sizes and (m in mandatory or (rescue and m == 0)):
                return 0, 0, 0
            if not sizes:
                continue
            largest += max(sizes)
            smallest += min(item[1] for item in options if item[0])
            # For recovery the count from the union of exits is an upper
            # bound only. Overlap between their sets of words is possible.
            union += sum(item[2] for item in options)
        return largest, smallest, union

    initial = (None, 0) if start else (0, None)
    a, b, paths = visit(0, initial, start)
    all_int = visit(0, initial, start, (0, width-1))[0]
    return dict(words=a, local_tie_min=b, paths=paths, both=all_int,
                states=visit.cache_info().currsize)


def fixed(game, rescue):
    values = forward(game, rescue)
    backward = solve(game, 8, rescue)
    for name in ("free", "both"):
        row = backward["modes"][name]
        assert row["words"] == values["words" if name == "free" else "both"]
        if row["words"]:
            count, _ = audit(game, row["layers"])
            assert count == row["words"]
    return values


def forced_pair(game, masks):
    """Exhibit opposite unique exits for the same word at two price futures."""
    layers, end, start = game
    q = len(layers[0][0])//8
    suffix = [{end[1]-end[0]: ()}]
    for table, m in reversed(list(zip(layers, masks, strict=True))):
        choices = {}
        for price in range(q):
            for d, tail in suffix[-1].items():
                a, b = extend(table, (0, d), price*8+m, backward=True)
                choices.setdefault(b-a, (price,)+tail)
        suffix.append({v: choices[v] for v in (min(choices), max(choices))})
    suffix.reverse()
    current = {(0, None) if start == 0 else (None, 0): ()}
    for i, (table, m) in enumerate(zip(layers, masks, strict=True), 1):
        next_rows = {}
        lo, hi = min(suffix[i]), max(suffix[i])
        for pair, prefix in current.items():
            for price in range(q):
                costs = normalize(extend(table, pair, price*8+m))
                seen = prefix+(price,)
                next_rows.setdefault(costs, seen)
                if None not in costs and lo < costs[0]-costs[1] < hi:
                    a, b = costs
                    return dict(cut=i, prefix=seen, low=suffix[i][lo], high=suffix[i][hi],
                                delta=a-b, endpoints=[lo, hi], penalties=[a-b-lo, hi-a+b])
        current = next_rows
    return None


def exhaustive(game, width, rescue):
    """Check all subsets by literal path enumeration and prefix compatibility."""
    layers, end, start = game
    best = [0, 0, 0]
    paths = {}
    for word in product(range(width), repeat=len(layers)):
        current = [(0, (start,))]
        for table, m in zip(layers, word, strict=True):
            current = [(cost+c, row+(f,)) for cost, row in current for c, f, _ in table[row[-1]][m]]
        optimum = min(cost+end[row[-1]] for cost, row in current)
        paths[word] = [row for cost, row in current if cost+end[row[-1]] == optimum]
    words = list(paths)
    zero = words[0]
    for bits in range(1, 1 << len(words)):
        selected = {word for j, word in enumerate(words) if bits & 1 << j}
        if rescue and any(w[:i]+zero[i:] not in selected for w in selected for i in range(len(w))):
            continue
        def compatible(seq, seen):
            if not seq:
                return True
            w = seq[0]
            for path in paths[w]:
                incoming = {w[:i]: path[i] for i in range(1, len(path))}
                if all(seen.get(k, v) == v for k, v in incoming.items()):
                    if compatible(seq[1:], seen | incoming):
                        return True
            return False
        if compatible(sorted(selected), {}):
            best[0] = max(best[0], len(selected))
            if zero in selected:
                best[1] = max(best[1], len(selected))
                if words[-1] in selected:
                    best[2] = max(best[2], len(selected))
    return best


def tests():
    rng = random.Random(127)
    for _ in range(80):
        def row():
            return [(rng.randrange(4), f, f) for f in (0, 1)]
        layers = [[[row() for m in range(2)] for p in (0, 1)] for i in range(3)]
        game = layers, (rng.randrange(3), rng.randrange(3)), rng.randrange(2)
        for rescue in (False, True):
            literal = exhaustive(game, 2, rescue)
            estimate = forward(game, rescue)
            assert [literal[0], literal[2]] == [estimate["words"], estimate["both"]]
            for prune in (False, True):
                actual = solve(game, 2, rescue, prune)["modes"]
                assert literal == [actual[name]["words"] for name in ("free", "zero", "both")]


def main():
    tests()
    base, extra = profiles()
    known = {}
    for name, game in (base | extra).items():
        fixed_rows = dict(free=fixed(game, False), rescue=fixed(game, True))
        known[name] = fixed_rows
        r = fixed_rows["rescue"]
        print(name, fixed_rows["free"]["words"], r["words"], r["both"],
              r["paths"]-r["words"], r["words"]-r["local_tie_min"], flush=True)
    conflict = {}
    for name, games in (("base", base), ("all", base | extra)):
        game = pool(list(games.values()))
        pair = forced_pair(game, [0]*12)
        assert pair
        print(name, pair, flush=True)
        conflict[name] = dict(names=list(games), **pair)
    result = json.dumps(dict(exhaustive=160, known=known, conflict=conflict), indent=2)+"\n"
    if len(sys.argv) > 1:
        assert Path(sys.argv[1]).read_text() == result
    else:
        Path("recovery.json").write_text(result)


if __name__ == "__main__":
    main()
