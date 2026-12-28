"""Maximize the number of independently variable flags with no future reads.

An anchor mask is repeated at each layer. Any subset of the free bits may
change. The profile is known before dispatch. Costs are additive integers.
"""

from collections import defaultdict
from functools import lru_cache
import json
from math import inf
from pathlib import Path
import sys

from layout_advice_test import optima
from layout_alphabets import panel
from layout_lookahead import step, transitions


def add_minimal(bucket, support, example):
    """Discard a word if a submask already provides the same price state."""
    if any((key & support) == key for key in bucket):
        return
    for key in list(bucket):
        if (key & support) == support:
            del bucket[key]
    bucket[support] = example


def move(front, table, at, width, anchor, backward):
    result = defaultdict(dict)
    for state, masks in front.items():
        for m in range(1 << width):
            if backward:
                target = step(table, m, state)
            else:
                costs = [inf, inf]
                for p, prefix in enumerate(state):
                    for c, f, _ in table[p][m]:
                        costs[f] = min(costs[f], prefix+c)
                target = tuple(c-min(costs) for c in costs)
            diff = (m ^ anchor) << (at*width)
            for key, w in masks.items():
                word = (m,)+w if backward else w+(m,)
                add_minimal(result[target], key | diff, word)
    return result


def supports(game, anchor):
    """Return all inclusion-minimal conflicting unions and one pair per union."""
    layers, terminal, start = game
    width = (len(layers[0][0])-1).bit_length()
    prefixes = [{tuple(0 if p == start else inf for p in (0, 1)): {0: ()}}]
    for i, table in enumerate(layers):
        prefixes.append(move(prefixes[-1], table, i, width, anchor, False))
    suffix = {terminal[1]-terminal[0]: {0: ()}}
    edges = {}
    for i in reversed(range(len(layers))):
        for (u0, u1), masks in prefixes[i+1].items():
            low, high = {}, {}
            for delta, tails in suffix.items():
                if u1+delta == u0:
                    continue
                group = high if u1+delta > u0 else low
                for bits, tail in tails.items():
                    add_minimal(group, bits, tail)
            for left, a in low.items():
                for right, b in high.items():
                    for head, prefix in masks.items():
                        add_minimal(edges, head | left | right, (i, prefix+a, prefix+b))
        suffix = move(suffix, layers[i], i, width, anchor, True)
    for i, a, b in edges.values():
        assert a[:i+1] == b[:i+1]
        assert optima(game, a)[1][i] == {1}
        assert optima(game, b)[1][i] == {0}
    assert 0 not in edges
    return edges


def bits(number):
    while number:
        yield number & -number
        number &= number-1


def freeze(edges):
    """Hit every forbidden union while fixing as few bits as possible."""
    @lru_cache(None)
    def minimum(remaining):
        if not remaining:
            return 0
        return min((bit | minimum(tuple(e for e in remaining if not e & bit))
                    for bit in bits(remaining[0])), key=lambda x: (x.bit_count(), x))

    fixed = minimum(tuple(sorted(edges, key=lambda x: (x.bit_count(), x))))
    minimum.cache_clear()
    return fixed


def summarize(edges, width, blocks):
    fixed = freeze(edges)
    n = width*blocks
    assert fixed < 1 << n and all(e & fixed for e in edges)
    return dict(free=n-fixed.bit_count(), fixed=fixed, edges=len(edges))


def solve(kind, width, blocks):
    games = {name: transitions(k, raw["rows"], raw["final_ns"])[:3]
             for name, k, raw in panel() if k == kind}
    assert len(games) == 16
    result = {}
    for anchor in (0, (1 << width)-1):
        pooled = {}
        individual = {}
        for profile, game in games.items():
            edges = supports(game, anchor)
            summary = summarize(edges, width, blocks)
            print(profile, anchor, summary, flush=True)
            individual[profile] = summary
            for key, (i, a, b) in edges.items():
                add_minimal(pooled, key, [profile, i+1, a, b])
        common = summarize(pooled, width, blocks)
        print("common", kind, anchor, common, flush=True)
        result[str(anchor)] = dict(common=common, individual=individual,
                                   witnesses=dict(sorted(pooled.items())))
    return result


if __name__ == "__main__":
    report = {"axis": solve("axis", 3, 12), "mobile": solve("mobile", 2, 16)}
    output = json.dumps(report, separators=(",", ":"), sort_keys=True)+"\n"
    if len(sys.argv) > 1:
        assert Path(sys.argv[1]).read_text() == output
    else:
        Path("feedback.json").write_text(output)
