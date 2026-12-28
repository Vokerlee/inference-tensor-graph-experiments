"""Audit one-shot dispatch with an independent pair witness and flow checker."""

from itertools import combinations, product
import json
from math import inf
from pathlib import Path
import random
import sys

from layout_advice import Advice
from layout_lookahead import transitions


ROOT = Path("reports/statistics/2026-12-28-layout-dispatch")
REPLAY = ROOT.parent / "2026-12-28-layout-lookahead" / "replay"


def optima(game, w):
    """Minimum path cost and possible exits at each cut, independent of advice."""
    layers, end, start = game
    before = [[0 if p == start else inf for p in (0, 1)]]
    for layer, m in zip(layers, w, strict=True):
        cost = [inf, inf]
        for p in range(2):
            for c, f, _ in layer[p][m]:
                cost[f] = min(cost[f], before[-1][p]+c)
        before.append(cost)
    after = end
    allowed = []
    for i in reversed(range(len(w))):
        path = [a+b for a, b in zip(before[i+1], after)]
        allowed.append({f for f, v in enumerate(path) if v == min(path)})
        after = [min(c+after[f] for c, f, _ in row[w[i]]) for row in layers[i]]
    return after[start], list(reversed(allowed))


def verify_word(game, policy, w):
    value, forced = optima(game, w)
    layers, end, p = game
    cost = 0
    code = policy.encode(w)
    route = policy.route(iter(w), code)
    for layer, m, (k, f) in zip(layers, w, route, strict=True):
        c, = [c for c, y, idx in layer[p][m] if y == f and k == idx]
        cost += c
        p = f
    assert cost+end[p] == value
    return code, forced


def conflicts(a, b, x, y):
    for first, second, left, right in zip(a, b, x, y, strict=True):
        if first != second:
            return False
        if left.isdisjoint(right):
            return True
    return False


def certify(game, policy):
    """Check that the message set covers every word without iterating over words."""
    layers, end, start = game
    initial = tuple(0 if p == start else inf for p in (0, 1))
    live = {(initial, policy.pool): 1}
    widths = []
    for i, layer in enumerate(layers):
        widths.append(len(live))
        nxt = {}
        for (u, n), multiplicity in live.items():
            for m in range(len(layer[0])):
                v, dst, flow, kernels = policy.advance(i, u, n, m)
                prices = [min((u[p]+c for p in range(2) for c, y, _ in layer[p][m] if y == f),
                              default=inf) for f in range(2)]
                assert v == tuple(value-min(prices) for value in prices)
                assert all(sum(flow[p]) <= n[p] for p in range(2))
                for f in (0, 1):
                    assert sum(row[f] for row in flow) == dst[f]
                    for p in (0, 1):
                        assert flow[p][f] >= 0
                        if flow[p][f]:
                            assert any(y == f and k == kernels[p, f] and u[p]+c == prices[f]
                                       for c, y, k in layer[p][m])
                key = v, dst
                nxt[key] = nxt.get(key, 0) + multiplicity
        live = nxt
    for (u, pool) in live:
        assert sum(pool) == 1
        terminal = [a+b for a, b in zip(u, end)]
        assert terminal[pool.index(1)] == min(terminal)
    cert = policy.witnesses()
    assert len(cert) == len(set(cert)) == policy.count
    pairs = [verify_word(game, policy, w) for w in cert]
    assert len({code for code, _ in pairs}) == policy.count
    for i, j in combinations(range(len(cert)), 2):
        assert conflicts(cert[i], cert[j], pairs[i][1], pairs[j][1])
    return dict(words=sum(live.values()), messages=policy.count, bits=(policy.count-1).bit_length(),
                peak=max(widths + [len(live)]), records=sum(widths),
                witnesses=["".join(map(str, w)) for w in cert])


def audit():
    rng = random.Random(48702)
    cases = words = 0
    for n in range(1, 7):
        for _ in range(80):
            def row():
                out = rng.choice(((0,), (1,), (0, 1), (0, 1)))
                return [(rng.randrange(4), f, f) for f in out]
            layers = [[[row(), row()] for _ in range(2)] for _ in range(n)]
            game = layers, (rng.randrange(4), rng.randrange(4)), rng.randrange(2)
            policy = Advice(game)
            assert certify(game, policy)["words"] == 2**n
            for w in product(range(2), repeat=n):
                verify_word(game, policy, w)
                words += 1
            cases += 1
    return dict(cases=cases, words=words)


def run():
    report = dict(audit=audit(), profiles={})
    for path in sorted(REPLAY.glob("*-?-?.json")):
        data = json.loads(path.read_bytes())
        name = path.stem
        game = transitions(name.split("-")[0], data["rows"], data["final_ns"])[:3]
        policy = Advice(game)
        record = certify(game, policy)
        assert record["words"] == (2**36 if name.startswith("axis") else 2**32)
        report["profiles"][name] = record
        print(name, {k: v for k, v in record.items() if k != "witnesses"})
    assert len(report["profiles"]) == 8
    if len(sys.argv) > 1:
        assert json.loads(Path(sys.argv[1]).read_bytes()) == report
    else:
        Path("advice.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    run()
