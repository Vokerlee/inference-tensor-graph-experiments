"""Independently verify lookahead by pairs of conflicting precision sequences.

Usage: python3 -B scripts/layout_cuts.py DIRECTORY
DIRECTORY is the archived 'replay' directory with axis-*.json and mobile-*.json.
"""

from itertools import product
import json
from pathlib import Path
import random
import sys

from layout_lookahead import compile_policy, load_profile, transitions


def extend(table, pair, token, backward=False):
    """Minimum cost to each output or from each input, with None for unreachable."""
    values = [None, None]
    for p in (0, 1):
        for c, f, _ in table[p][token]:
            a, b = (f, p) if backward else (p, f)
            if pair[a] is not None:
                v = pair[a] + c
                if values[b] is None or v < values[b]:
                    values[b] = v
    if values == [None, None]:
        raise ValueError("each mask must permit a continuation")
    return values


def normalize(pair):
    baseline = min(x for x in pair if x is not None)
    return tuple(None if x is None else x-baseline for x in pair)


def frontiers(layers, start, terminal):
    """Keep one witness string for each distinct normalized prefix/suffix pair."""
    size = len(layers[0][0])
    initial = [None, None]
    initial[start] = 0
    left = [{tuple(initial): ()}]
    for table in layers:
        states = {}
        for pair, word in left[-1].items():
            for m in range(size):
                state = normalize(extend(table, pair, m))
                states.setdefault(state, word+(m,))
        left.append(states)
    right = [{normalize(terminal): ()}]
    for table in reversed(layers):
        states = {}
        for pair, word in right[-1].items():
            for m in range(size):
                state = normalize(extend(table, pair, m, True))
                states.setdefault(state, (m,)+word)
        right.append(states)
    return left, right[::-1]


def cut_costs(layers, terminal, start, masks, end):
    """Price a specified pair of words directly without normalizing."""
    value = [None, None]
    value[start] = 0
    for i in range(end):
        value = extend(layers[i], value, masks[i])
    tail = terminal
    for i in reversed(range(end, len(masks))):
        tail = extend(layers[i], tail, masks[i], True)
    return tuple(a+b for a, b in zip(value, tail, strict=True))


def conflict(layers, terminal, start, h, left, right):
    size = len(layers[0][0])
    best = None
    for i in range(1, len(layers)-h):
        prefixes = [(p[1]-p[0], w) for p,w in left[i].items() if None not in p]
        if not prefixes:
            continue
        for visible in product(range(size), repeat=h):
            extremes = []
            for state, future in right[i+h].items():
                tail = state
                for j in reversed(range(h)):
                    tail = extend(layers[i+j], tail, visible[j], True)
                extremes.append((tail[1]-tail[0], future))
            (lo, suffix1), (hi, suffix0) = min(extremes), max(extremes)
            for difference, prefix in prefixes:
                # The two strict cost differences have opposite signs.
                margin = min(hi+difference, -lo-difference)
                if margin <= 0 or (best and margin <= best["margin_ns"]):
                    continue
                words = [prefix+visible+s for s in (suffix0, suffix1)]
                costs = [cut_costs(layers, terminal, start, word, i) for word in words]
                assert words[0][:i+h] == words[1][:i+h]
                assert min(costs[0][1]-costs[0][0], costs[1][0]-costs[1][1]) == margin
                best = dict(cut=i, margin_ns=margin, words=words, costs_ns=costs)
    return best


def certify(layers, terminal, start, limit=3):
    left, right = frontiers(layers, start, terminal)
    pairs = []
    for h in range(min(limit+1, len(layers))):
        pair = conflict(layers, terminal, start, h, left, right)
        policy = compile_policy(layers, terminal, start, h)
        assert bool(policy) == (pair is None)
        if policy:
            return dict(minimum=h, conflicts=pairs, entries=sum(map(len, policy)),
                        prefixes=list(map(len, left)), suffixes=list(map(len, right)))
        pairs.append(pair)
    return dict(minimum=None, conflicts=pairs)


def exhaustive_game(layers, terminal, start, h):
    """Direct quantifier order on small games. No extrema or Bellman pruning."""
    size, n = len(layers[0][0]), len(layers)
    optimum = {}
    for word in product(range(size), repeat=n):
        paths = [(start, 0)]
        for table, m in zip(layers, word, strict=True):
            paths = [(f, t+c) for p,t in paths for c,f,_ in table[p][m]]
        optimum[word] = min(t+terminal[p] for p,t in paths)

    def can(i, p, total, revealed):
        if i == n:
            return total + terminal[p] == optimum[revealed]
        if len(revealed) < min(n, i+h+1):
            return all(can(i, p, total, revealed+(m,)) for m in range(size))
        return any(can(i+1, f, total+c, revealed) for c,f,_ in layers[i][p][revealed[i]])

    return can(0, start, 0, ())


def self_test():
    rng = random.Random(1971)
    histogram = [0]*5
    for n in range(2, 6):
        for _ in range(80):
            def edges():
                keep = rng.choice([(0,), (1,), (0, 1), (0, 1)])
                return tuple((rng.randrange(4), f, f) for f in keep)
            layers = [[ [edges(), edges()] for _ in range(2)] for _ in range(n)]
            args = layers, (rng.randrange(4), rng.randrange(4)), rng.randrange(2)
            result = certify(*args, limit=n-1)
            h = result["minimum"]
            assert h is not None
            for d in range(n):
                assert exhaustive_game(*args, d) == (d >= h)
            histogram[h] += 1
    return histogram


def main(folder):
    report = {"games": self_test()}
    for name in ("mobile", "axis"):
        for scale in (0, 1, 2):
            report[f"{name}-archive-{scale}"] = certify(*load_profile(name, scale)[:3])
        paths = sorted(folder.glob(name+"-*.json"))
        assert len(paths) == 4
        for path in paths:
            record = json.loads(path.read_bytes())
            tables = transitions(name, record["rows"], record["final_ns"])
            cert = certify(*tables[:3])
            assert cert["minimum"] == record["h"]
            report[path.stem] = cert
    Path("cuts.json").write_text(json.dumps(report, indent=2)+"\n")
    for key, row in report.items():
        if key != "games":
            print(key, row["minimum"], [p["margin_ns"] for p in row["conflicts"]])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
