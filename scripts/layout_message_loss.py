"""Bounds on the price of removing bits from an exact dispatch message.

Relax each nonnegative reduced edge cost independently to obtain a
necessary condition. An actual dispatcher must pay the sum. Track its
true worst cost across all requests, including the terminal conversion.
"""

import json
from math import inf
from pathlib import Path

from layout_advice import Advice, Need, demand
from layout_advice_test import REPLAY
from layout_lookahead import transitions


def prices(game, policy):
    layers, end, _ = game
    levels = []
    for layer, step in zip(layers, policy.steps, strict=True):
        level = {}
        for u, row in step.items():
            items = []
            for symbol, (v, _, _) in enumerate(row):
                best = {}
                for p, line in enumerate(layer):
                    if u[p] == inf:
                        continue
                    for cost, f, kernel in line[symbol]:
                        best[p, f] = min(best.get((p, f), (inf, 0)), (u[p]+cost, kernel))
                shift = min(c for c, k in best.values())
                items.append((v, {key: (c-shift-v[key[1]], k)
                                  for key, (c, k) in best.items()}))
            level[u] = items
        levels.append(level)
    final = {}
    for u in policy.needs[-1]:
        pair = tuple(x+y for x, y in zip(u, end))
        final[u] = tuple(x-min(pair) for x in pair)
    return levels, final


def relax(policy, data, cap):
    levels, final = data
    policy.steps = []
    policy.needs = [{} for _ in range(len(levels)+1)]
    for i, layer in enumerate(levels):
        table = {}
        for u, row in layer.items():
            items = []
            for v, edges in row:
                allowed = [0, 0]
                kernel = {}
                for (p, f), (excess, k) in edges.items():
                    if excess <= cap[i]:
                        allowed[f] |= 1 << p
                        kernel[p, f] = k
                items.append((v, tuple(allowed), kernel))
            table[u] = items
        policy.steps.append(table)
    for u, (a, b) in final.items():
        policy.needs[-1][u] = Need(int(b > cap[-1]), int(a > cap[-1]), 1)
    for i in reversed(range(len(levels))):
        for u, row in policy.steps[i].items():
            policy.needs[i][u] = demand((parents, policy.needs[i+1][v])
                                       for v, parents, _ in row)
    policy.count = policy.needs[0][policy.root].total
    policy.pool = tuple(policy.count if p == policy.start else 0 for p in (0, 1))
    return policy.count


def charge(policy, data):
    levels, final = data
    initial = (policy.root, policy.pool)
    paths = {initial: [[(0, "")]*x for x in policy.pool]}
    for i, layer in enumerate(levels):
        future = {}
        for (u, pool), sources in paths.items():
            for m, (_, edges) in enumerate(layer[u]):
                v, dst, flow, _ = policy.advance(i, u, pool, m)
                targets = future.setdefault((v, dst), [[(-1, "")]*x for x in dst])
                for p in range(2):
                    for f in range(2):
                        if not flow[p][f]:
                            continue
                        delta = edges[p, f][0]
                        for r in range(flow[p][f]):
                            value, word = sources[p][r + (flow[p][0] if f else 0)]
                            assert value >= 0
                            j = r + (flow[0][f] if p else 0)
                            targets[f][j] = max(targets[f][j], (value+delta, word+str(m)))
        paths = future
    return max((cost+final[u][p], word)
               for (u, pool), sources in paths.items()
               for p, items in enumerate(sources) for cost, word in items)


def profile(game):
    policy = Advice(game)
    data = prices(game, policy)
    levels, final = data
    costs = [{d for row in layer.values() for _, es in row for d, _ in es.values()}
             for layer in levels] + [{x for pair in final.values() for x in pair if x < inf}]
    options = sorted(set.union(*costs))
    out = []
    for bits in reversed(range((policy.count-1).bit_length()+1)):
        lo, hi = -1, len(options)-1
        while hi-lo > 1:
            mid = (lo+hi)//2
            if relax(policy, data, [options[mid]]*len(costs)) <= 2**bits:
                hi = mid
            else:
                lo = mid
        bound = options[hi]
        if bound:
            assert relax(policy, data, [bound-1]*len(costs)) > 2**bits
            words = ["".join(map(str, w)) for w in policy.witnesses()[:2**bits+1]]
        else:
            words = []
        caps = [max(v for v in table if v <= bound) for table in costs]
        assert relax(policy, data, caps) <= 2**bits
        best = charge(policy, data), caps
        for seq in (range(len(caps)), reversed(range(len(caps)))):
            if best[0][0] == bound:
                break
            restricted = caps.copy()
            for i in seq:
                restricted[i] = 0
                if relax(policy, data, restricted) > 2**bits:
                    restricted[i] = caps[i]
            relax(policy, data, restricted)
            best = min(best, (charge(policy, data), restricted))
        (value, word), cap = best
        assert value >= bound
        out.append(dict(bits=bits, lower=bound, upper=value, caps=cap,
                        worst=word, witnesses=words))
        print(bits, bound, value, word, cap, flush=True)
    return out


if __name__ == "__main__":
    report = {}
    for path in sorted(REPLAY.glob("*-?-?.json")):
        data = json.loads(path.read_bytes())
        name = path.stem
        print(name)
        game = transitions(name.split("-")[0], data["rows"], data["final_ns"])[:3]
        report[name] = profile(game)
    Path("penalties.json").write_text(json.dumps(report, indent=2)+"\n")
