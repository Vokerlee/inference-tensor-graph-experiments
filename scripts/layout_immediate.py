"""Compile an executable immediate policy for a blockwise product of mask sets."""

from layout_lookahead import step


def compile_immediate(game, allowed):
    layers, end, _ = game
    assert len(layers) == len(allowed) and all(allowed)
    prices = {end[1]-end[0]}
    safe = {0, 1}
    policy = []
    for layer, choices in reversed(list(zip(layers, allowed, strict=True))):
        entries = {}
        for p, row in enumerate(layer):
            for m in choices:
                actions = row[m]
                usable = [(f, k) for c, f, k in actions if f in safe
                          and all(c+f*d <= a+g*d for a, g, _ in actions for d in prices)]
                if usable:
                    entries[p, m] = min(usable)
        safe = {p for p in (0, 1) if all((p, m) in entries for m in choices)}
        policy.append({key: value for key, value in entries.items() if key[0] in safe})
        prices = {step(layer, m, d) for m in choices for d in prices}
        prices = {min(prices), max(prices)}
    return policy[::-1] if game[2] in safe else None


def audit_policy(game, allowed, policy):
    """Prove zero maximum excess against every rival path on every allowed word."""
    layers, terminal, start = game
    live = {(start, start): 0}
    for table, choices, row in zip(layers, allowed, policy, strict=True):
        next_costs = {}
        for (p, r), excess in live.items():
            for m in choices:
                f, k = row[p, m]
                own, = [c for c, exit_id, idx in table[p][m] if (exit_id, idx) == (f, k)]
                for cost, other, _ in table[r][m]:
                    key = f, other
                    gap = excess+own-cost
                    next_costs[key] = max(next_costs.get(key, gap), gap)
        live = next_costs
    worst = max(v+terminal[p]-terminal[r] for (p, r), v in live.items())
    assert worst == 0
