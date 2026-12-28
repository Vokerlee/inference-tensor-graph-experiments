"""Audit joint coding on every legal word via a count-preserving product."""

import json
from math import inf
from pathlib import Path
import random
import sys

from layout_advice import Advice
from layout_advice_test import REPLAY, optima
from layout_joint_stream import JointStream, widths
from layout_lookahead import transitions


def audit(game, protocol):
    layers, end, start = game
    assert protocol.count == 1
    current = {protocol.root: 1}
    states = []
    transitions_count = []
    for i, layer in enumerate(layers):
        future = {}
        states.append(sum(sum(pool) for u, pool in current))
        arcs = 0
        for node, paths in current.items():
            (u, pool) = node
            seen = set()
            rows = protocol.children(i, node)
            assert len(rows) == len(layer[0])
            for mask, (child, links) in enumerate(rows):
                v, dst = child
                dist = [inf, inf]
                for p in (0, 1):
                    for c, f, k in layer[p][mask]:
                        dist[f] = min(dist[f], u[p]+c)
                assert v == tuple(x-min(dist) for x in dist)
                used = set()
                for parent, key, kernel in links:
                    p, rank, packet = parent
                    f, number = key
                    assert parent not in seen and key not in used
                    assert 0 <= number < dst[f] and 0 <= rank < pool[p]
                    assert 0 <= packet < 1 << protocol.packets[i]
                    assert any((k, y) == (kernel, f) and u[p]+c == dist[f] < inf
                               for c, y, k in layer[p][mask])
                    seen.add(parent)
                    used.add(key)
                assert len(used) == sum(dst) >= 1
                future[child] = future.get(child, 0)+paths
            arcs += len(seen)
        transitions_count.append(arcs)
        current = future
    for u, pool in current:
        costs = [a+b for a, b in zip(u, end)]
        assert sum(pool) == 1 and costs[pool.index(1)] == min(costs)
    return dict(words=sum(current.values()), widths=protocol.packets,
                states=states, arcs=transitions_count)


def sample(game, protocol, word):
    code = protocol.encode(word)
    decoded = list(protocol.decode(iter(code)))
    assert tuple(m for m, k, f in decoded) == tuple(word)
    value = 0
    layers, end, p = game
    for layer, (mask, kernel, f) in zip(layers, decoded, strict=True):
        cost, = [c for c, y, k in layer[p][mask] if y == f and k == kernel]
        value += cost
        p = f
    assert value+end[p] == optima(game, word)[0]
    return dict(word="".join(map(str, word)), packets=code, route=decoded)


def scan(game):
    layers, _, _ = game
    n = len(layers)
    size = len(layers[0][0])
    bits = size.bit_length()-1
    assert size == 1 << bits
    base = Advice(game)
    frontier = []
    for early in range(n*bits+1):
        for extra in range(early+1):
            packet = widths(n, bits, early, extra)
            profile = JointStream(base, packet)
            if profile.count == 1:
                result = audit(game, profile)
                assert result["words"] == size**n
                frontier.append(dict(early=early, extra=extra, **result))
                break
        if frontier and frontier[-1]["extra"] == 0:
            break
    assert frontier[-1]["extra"] == 0
    rng = random.Random(82991)
    examples = []
    for word in [(0,)*n, (size-1,)*n]+[tuple(rng.randrange(size) for _ in range(n))
                                      for _ in range(32)]:
        examples.append(sample(game, profile, word))
    return dict(frontier=frontier, examples=examples[:2])


if __name__ == "__main__":
    report = {}
    for path in sorted(REPLAY.glob("*-?-?.json")):
        data = json.loads(path.read_bytes())
        name = path.stem
        game = transitions(name.split("-")[0], data["rows"], data["final_ns"])[:3]
        result = scan(game)
        print(name, [(r["early"], r["extra"], sum(r["arcs"])) for r in result["frontier"]])
        report[name] = result
    assert len(report) == 8
    encoded = json.dumps(report, indent=2)+"\n"
    if len(sys.argv) > 1:
        assert json.loads(encoded) == json.loads(Path(sys.argv[1]).read_bytes())
    else:
        Path("joint.json").write_text(encoded)
