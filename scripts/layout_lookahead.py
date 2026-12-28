"""Compile minimum-lookahead kernel dispatch on a chain with two layouts.

A precision mask is an input to the dispatcher. It is never optimized here.
Run with standard Python 3.12 from the repository root.
"""

import hashlib
import json
import random
import statistics
import time
from itertools import product
from pathlib import Path

from pbqp_kernel_plan import FORMATS, OPTIONS, mode, price


def axis_mask(option):
    return sum(1 << i for i, value in enumerate(option) if value == 2)


def load_profile(name, factor=1):
    path = Path(f"reports/statistics/2026-12-27-pbqp-{name}/plans.json")
    data = json.loads(path.read_bytes())
    values = transitions(name, data["rows"], data["final_ns"], factor)
    layers, terminal, start, mask, options = values
    return layers, terminal, start, data, mask, options, hashlib.sha256(path.read_bytes()).hexdigest()


def transitions(name, rows, final, factor=1):
    """Build the same min-plus tables on archived and newly measured profiles."""
    mobile = name == "mobile"
    options = OPTIONS if mobile else tuple(product(range(3), repeat=3))
    mask = mode if mobile else axis_mask
    size = 4 if mobile else 8
    layers = []
    for row in rows:
        table = [[{} for _ in range(size)] for _ in range(2)]
        for p, k in product(range(2), range(len(options))):
            a = options[k]
            if mobile:
                f = FORMATS[a[2]]
                core = price(row, p, a, "independent")
                copies = price(row, p, a) - core
            else:
                f = (0, 1, 0)[a[2]]
                core = row["cost"][k]
                copies = row["transpose"][p] if p != (0, 1, 1)[a[0]] else 0
            edges = table[p][mask(a)]
            candidate = (core + factor * copies, k)
            edges[f] = min(edges.get(f, candidate), candidate)
        layers.append([[tuple((c, f, k) for f, (c, k) in sorted(edges.items()))
                        for edges in by_mask] for by_mask in table])
    terminal = (factor * final, 0) if mobile else (0, factor * final)
    return layers, terminal, int(mobile), mask, options


def step(table, m, d):
    costs = [min(c + f*d for c, f, _ in row[m]) for row in table]
    return costs[1] - costs[0]


def extrema(layers, terminal):
    """Both attainable endpoints of the continuation cost difference."""
    lo = hi = terminal[1] - terminal[0]
    bounds = [(lo, hi)]
    for table in reversed(layers):
        values = [step(table, m, d) for m in range(len(table[0])) for d in (lo, hi)]
        lo, hi = min(values), max(values)
        bounds.append((lo, hi))
    return bounds[::-1]


def compile_policy(layers, terminal, start, h):
    """Return a table or None if some precision string defeats every h-policy."""
    n, size = len(layers), len(layers[0][0])
    bounds = extrema(layers, terminal)
    policy = [{} for _ in layers]
    for i in reversed(range(n)):
        end = min(i + h + 1, n)
        for word in product(range(size), repeat=end-i):
            lo, hi = bounds[end]
            for j in range(end-1, i, -1):
                lo, hi = sorted(step(layers[j], word[j-i], d) for d in (lo, hi))
            next_words = [word[1:]]
            if end < n:
                next_words = [word[1:] + (m,) for m in range(size)]
            for p in (0, 1):
                edges = layers[i][p][word[0]]
                for c, f, k in edges:
                    if any(c + f*d > t + g*d for d in (lo, hi) for t, g, _ in edges):
                        continue
                    if i+1 < n and any((f, w) not in policy[i+1] for w in next_words):
                        continue
                    policy[i][p, word] = (c, f, k)
                    break
    if all((start, w) in policy[0] for w in product(range(size), repeat=min(n, h+1))):
        return policy
    return None


def dispatch(policy, start, word, h):
    p, kernels = start, []
    for i, row in enumerate(policy):
        _, p, k = row[p, word[i:i+h+1]]
        kernels.append(k)
    return kernels


def offline(layers, terminal, start, word):
    """Strong control: only two scalar values per layer and prefiltered edges."""
    v, choices = terminal, []
    for table, m in zip(reversed(layers), reversed(word), strict=True):
        a, b = table[0][m], table[1][m]
        c, f, k = a[0]
        u = c + v[f]
        if len(a) == 2 and a[1][0] + v[1] < u:
            c, f, k = a[1]
            u = c + v[f]
        c, g, j = b[0]
        t = c + v[g]
        if len(b) == 2 and b[1][0] + v[1] < t:
            c, g, j = b[1]
            t = c + v[g]
        v = (u, t)
        choices.append(((f, k), (g, j)))
    p, kernels = start, []
    for row in reversed(choices):
        p, k = row[p]
        kernels.append(k)
    return v[start], kernels


def evaluate(layers, terminal, start, word, kernels):
    total, p = 0, start
    for table, m, k in zip(layers, word, kernels, strict=True):
        (cost, p, _), = [edge for edge in table[p][m] if edge[2] == k]
        total += cost
    return total + terminal[p]


def witness(layers, terminal, start, size):
    """Search reachable difference states for a necessary decision fork."""
    states = {(start, start): (0, (), ())}
    # For greedy dispatch and an unconstrained comparator, maximize regret.
    for i, table in enumerate(layers):
        following = {}
        for (p, q), (gap, masks, trace) in states.items():
            for m in range(size):
                t, f, _ = min((c + (terminal[g] if i+1 == len(layers) else 0), g, k)
                              for c, g, k in table[p][m])
                for c, g, _ in table[q][m]:
                    value = gap + t - c - (terminal[g] if i+1 == len(layers) else 0)
                    key = f, g
                    choice = value, masks + (m,), trace + ((f, g),)
                    following[key] = max(following.get(key, choice), choice)
        states = following
    value, masks, trace = max(states.values())
    return dict(greedy_gap_ns=value, masks=masks, outputs=trace)


def test_examples():
    # A two-state family in which the first block must predict the last mask.
    for n in range(2, 6):
        choose = [[((0, 0, 0), (0, 1, 1))]*2 for _ in range(2)]
        keep = [[((0, p, p),)]*2 for p in range(2)]
        reveal = [[((int(p != m), 0, 0),) for m in range(2)] for p in range(2)]
        layers = [choose] + [keep]*(n-2) + [reveal]
        for h in range(n):
            policy = compile_policy(layers, (0, 0), 0, h)
            assert bool(policy) == (h == n-1)
    # At a tie, neither state may admit optimal continuation under both masks.
    layers = [choose, [[((0, 0, 0), (0, 1, 1))]*2, [((0, 1, 1),)]*2],
              [[((0, 0, 0),), ((1, 0, 0),)], [((1, 0, 0),), ((0, 0, 0),)]]]
    assert compile_policy(layers, (0, 0), 0, 0) is None


def trial(name, factor):
    layers, terminal, start, data, mask, options, digest = load_profile(name, factor)
    size = len(layers[0][0])
    ans = dict(profile_sha256=digest, layers=len(layers), masks=size, factor=factor)
    ans.update(witness(layers, terminal, start, size))
    before = time.perf_counter_ns()
    for h in range(4):
        policy = compile_policy(layers, terminal, start, h)
        if policy:
            break
    else:
        return ans | dict(h=">3")
    ans.update(h=h, entries=sum(map(len, policy)), compile_ns=time.perf_counter_ns()-before)
    rng = random.Random(6717)
    words = [tuple(rng.randrange(size) for _ in layers) for _ in range(1024)]
    for record in data["records"]:
        word = tuple(mask(o) for o in record["path"])
        words.append(word)
    for word in words:
        cost, _ = offline(layers, terminal, start, word)
        assert evaluate(layers, terminal, start, word, dispatch(policy, start, word, h)) == cost
    # Compare every three-block precision pattern to direct format enumeration.
    for word in product(range(size), repeat=3):
        states = [(0, start)]
        for i, m in enumerate(word):
            states = [(s+c, f) for s, p in states for c, f, _ in layers[i][p][m]]
        assert offline(layers[:3], terminal, start, word)[0] == min(s+terminal[p] for s,p in states)
    if factor != 1:
        return ans
    agreement = []
    for percent in (0, 25, 50, 100):
        record = data["records"][data["names"][f"shared_{percent}"]]
        word = tuple(map(mask, record["path"]))
        cost, _ = offline(layers, terminal, start, word)
        assert cost == record["predicted_ns"]
        route = [list(options[k]) for k in dispatch(policy, start, word, h)]
        agreement.append(route == record["path"])
    ans["matched_routes"] = agreement
    words = words[:1024]
    methods = {"table": lambda w: dispatch(policy, start, w, h),
               "offline": lambda w: offline(layers, terminal, start, w)[1]}
    timings = {m: [] for m in methods}
    for r in range(34):
        order = list(methods)
        rng.shuffle(order)
        for m in order:
            fn = methods[m]
            before = time.perf_counter_ns()
            for word in words:
                fn(word)
            elapsed = time.perf_counter_ns()-before
            if r >= 3:
                timings[m].append(elapsed/len(words))
    ans.update(ns_per_plan=timings, medians={k: statistics.median(v) for k,v in timings.items()})
    return ans


if __name__ == "__main__":
    test_examples()
    output = {name:[trial(name, factor) for factor in (0, 1, 2)] for name in ("mobile", "axis")}
    Path("lookahead.json").write_text(json.dumps(output, indent=2)+"\n")
    for name, results in output.items():
        for row in results:
            print(name, {k:row[k] for k in ("factor","h","greedy_gap_ns","entries","medians") if k in row})
