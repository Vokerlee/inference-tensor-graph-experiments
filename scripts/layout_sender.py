"""Source lookahead for a fixed, uniquely encoded kernel dispatch table.

A decoder receives packets. Its sender observes precision requests in order.
A packet prefix is determined when all viable paths for the observed requests
have the same packet prefix. Compute that time without enumerating words.
"""

from collections import Counter
from itertools import product
import json
from pathlib import Path
import random
import sys

from layout_advice import Advice
from layout_advice_test import REPLAY
from layout_joint_stream import JointStream
from layout_lookahead import transitions


def flatten(source, pool):
    p, rank = source
    assert 0 <= rank < pool[p]
    return rank if p == 0 else pool[0]+rank


def layers(program):
    """One parent per child path. Every path must extend to a full word."""
    assert program.count == 1
    states = {program.root}
    for depth in range(len(program.packets)):
        layer = {}
        for node in sorted(states):
            arcs = []
            used = set()
            for child, links in program.children(depth, node):
                parent = [None]*sum(child[1])
                for src, dst, _ in links:
                    previous = flatten(src[:2], node[1])
                    used.add(previous)
                    index = flatten(dst, child[1])
                    assert parent[index] is None
                    parent[index] = previous
                assert None not in parent
                arcs.append((child, tuple(parent)))
            assert len(used) == sum(node[1])
            layer[node] = arcs
        yield layer
        states = {child for row in layer.values() for child, _ in row}
    assert all(sum(node[1]) == 1 for node in states)


def canonical(values):
    """Only equality matters. Number the classes in order of appearance."""
    rank = {}
    return tuple(rank.setdefault(v, len(rank)) for v in values)


def read_times(program):
    """Count complete words by least source prefix for each packet prefix."""
    transitions_by_depth = list(layers(program))
    alphabets = [len(next(iter(row.values()))) for row in transitions_by_depth]
    n = len(alphabets)
    suffix = [1]*(n+1)
    for i in reversed(range(n)):
        suffix[i] = suffix[i+1]*alphabets[i]
    prefix = Counter({program.root: 1})
    results = {}
    for i, layer in enumerate(transitions_by_depth, 1):
        next_prefix = Counter()
        for u, count in prefix.items():
            for child, _ in layer[u]:
                next_prefix[child] += count
        prefix = next_prefix
        if not program.packets[i-1]:
            continue
        pending = {(u, tuple(range(sum(u[1])))): count for u, count in prefix.items()}
        hist = [0]*(n+1)
        for t in range(i, n+1):
            new = Counter()
            for (node, colors), count in pending.items():
                if max(colors) == 0:
                    hist[t] += count*suffix[t]
                    continue
                assert t < n
                for child, parents in transitions_by_depth[t][node]:
                    inherited = canonical(colors[j] for j in parents)
                    new[child, inherited] += count
            pending = new
            if not pending:
                break
        assert sum(hist) == suffix[0]
        results[str(i)] = hist
    return results


def brute(program):
    """Group all words by observed letters, independent of rank propagation."""
    alphabets = [range(len(row[next(iter(row))])) for row in program.base.steps]
    encoded = {w: program.encode(w) for w in product(*alphabets)}
    n = len(alphabets)
    result = {}
    for i, size in enumerate(program.packets, 1):
        if not size:
            continue
        hist = [0]*(n+1)
        unseen = set(encoded)
        for t in range(n+1):
            allowed = {}
            for w in unseen:
                allowed.setdefault(w[:t], set()).add(encoded[w][:i])
            ready = {w for w in unseen if len(allowed[w[:t]]) == 1}
            hist[t] = len(ready)
            unseen -= ready
        result[str(i)] = hist
    return result


def self_test():
    rng = random.Random(331197)
    tested = 0
    for _ in range(300):
        n = rng.randrange(2, 7)
        game = ([[[[(rng.randrange(4), f, 2*p+f) for f in (0, 1)]
                   for _ in range(2)] for p in (0, 1)] for _ in range(n)],
                (0, rng.randrange(3)), 0)
        packets = [rng.randrange(1, 4)] + [rng.randrange(3) for _ in range(n-1)]
        code = JointStream(Advice(game), packets)
        if code.count != 1:
            continue
        assert read_times(code) == brute(code)
        tested += 1
    assert tested >= 100
    return tested


def profile(name, schedules):
    data = json.loads((REPLAY/(name+".json")).read_bytes())
    tables = transitions("axis", data["rows"], data["final_ns"])
    game = Advice(tables[:3])
    output = {}
    for key, packets in schedules.items():
        program = JointStream(game, packets)
        hist = read_times(program)
        deadlines = {i: max(j for j, v in enumerate(row) if v) for i, row in hist.items()}
        print(name, key, deadlines, "first", hist["1"], flush=True)
        output[key] = dict(packets=packets, deadlines=deadlines, word_counts=hist)
    return output


def main():
    report = {"enumerations": self_test()}
    print("enumerations", report["enumerations"], flush=True)
    records = REPLAY.parent.parent / "2026-12-28-layout-dispatch/advice"
    plans = json.loads((records/"joint.json").read_bytes())
    for name in ("axis-2-0", "axis-2-1"):
        schedules = {}
        for row in plans[name]["frontier"]:
            schedules.setdefault(str(36+row["extra"]), row["widths"])
        schedules["bytes"] = [8 if i in (1, 3, 5, 7, 11) else 0 for i in range(1, 13)]
        report[name] = profile(name, schedules)
    if len(sys.argv) > 1:
        assert report == json.loads(Path(sys.argv[1]).read_bytes())
    else:
        Path("sender.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
