"""Compile one optional whole-block INT8 request against a static schedule.

Each priced candidate has an identifier, an output layout and one charge
per input layout. All prices are integer nanoseconds. No model imports.
"""
from layout_cuts import certify
from layout_earliest import census
from layout_immediate import audit_policy, compile_immediate
from layout_lookahead import offline, witness


def make_game(profile):
    """Retain the cheapest realization of each request and exit."""
    width = max(m for m, _ in profile['options']) + 1
    layers = []
    for costs in profile["costs"]:
        layer = [[{} for _ in range(width)] for _ in range(2)]
        for k, ((m, f), prices) in enumerate(zip(profile["options"], costs, strict=True)):
            for p, price in enumerate(prices):
                edge = price, f, k
                row = layer[p][m]
                row[f] = min(row.get(f, edge), edge)
        layers.append([[tuple(row[k] for k in sorted(row)) for row in state] for state in layer])
    return layers, profile["terminal"], profile["start"]


def static(game, budget):
    """Minimum modelled price with at most budget INT8 blocks, last protected."""
    layers, end, start = game
    assert all(len(row) == 2 for layer in layers for row in layer)
    states = {(start, 0): (0, ())}
    for i, layer in enumerate(layers):
        next_states = {}
        for (p, used), (cost, prefix) in states.items():
            for m, exits in enumerate(layer[p]):
                if used + m > budget or i == len(layers) - 1 and m:
                    continue
                for price, f, _ in exits:
                    key = f, used + m
                    value = cost + price, prefix + (m,)
                    next_states[key] = min(next_states.get(key, value), value)
        states = next_states
    return min((v + end[p], word) for (p, _), (v, word) in states.items())


def compile_trial(game):
    """Choose one extra opportunity. A veto must recover the static optimum."""
    n = len(game[0])
    base, fixed = static(game, n // 4)
    best = base, n, fixed
    for i in range(n - 1):
        if fixed[i]:
            continue
        alternate = fixed[:i] + (1,) + fixed[i+1:]
        price = offline(*game, alternate)[0]
        if price >= base:
            continue
        menu = [(0, 1) if j == i else (m,) for j, m in enumerate(fixed)]
        if compile_immediate(game, menu) is not None:
            best = min(best, (price, i, alternate))
    price, site, alternate = best
    menu = [(0, 1) if j == site else (m,) for j, m in enumerate(fixed)]
    policy = compile_immediate(game, menu)
    audit_policy(game, menu, policy)
    assert offline(*game, fixed)[0] == base
    return dict(fixed=fixed, alternate=alternate, site=site if site < n else None,
                fixed_ns=base, alternate_ns=price, extra=static(game, n // 4 + 1)), policy


def immediate_route(game, policy, word):
    p = game[2]
    route = []
    for row, m in zip(policy, word, strict=True):
        p, k = row[p, m]
        route.append(k)
    return route


def local_rule(game):
    """Break ties by exit then kernel, with terminal conversion at the last block."""
    layers, end, _ = game
    result = []
    for i, layer in enumerate(layers):
        row = {}
        for p, state in enumerate(layer):
            for m, exits in enumerate(state):
                _, f, k = min((c + (end[f] if i + 1 == len(layers) else 0), f, k)
                              for c, f, k in exits)
                row[p, m] = f, k
        result.append(row)
    return result


def describe(game):
    layers, end, start = game
    peaks = census(*game)["peak"]
    h = max(peaks)
    report = certify(*game, limit=min(h, 5))
    if h <= 5:
        assert report["minimum"] == h
    return dict(peak=peaks, certificates=report, greedy=witness(layers, end, start, len(layers[0][0])))
