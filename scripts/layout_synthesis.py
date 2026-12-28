"""Synthesize a per-block precision interface for exact immediate dispatch.

The sender may vary every unfixed flag independently at the point of use.
A profile-specific policy must accept every word in the chosen product set.
No request from a later block is available when committing the current one.
"""

from functools import lru_cache
from itertools import product
import json
from pathlib import Path
import sys

from layout_alphabets import panel
from layout_lookahead import transitions


def options(width, mode):
    if mode == "alphabet":
        return [tuple(m for m in range(1 << width) if subset & (1 << m))
                for subset in range(1, 1 << (1 << width))]
    symbols = {"either": (0, 1, 2), "fp32": (0, 2), "int8": (1, 2)}[mode]
    return [tuple(m for m in range(1 << width)
                  if all(b == 2 or (m >> i) & 1 == b for i, b in enumerate(mask)))
            for mask in product(symbols, repeat=width)]


def evaluate(layer):
    """For each request return the two attainable extrema and safe input set."""
    @lru_cache(None)
    def action(m, low, high, safe):
        flags = 0
        delta = [0, 0]
        for p, row in enumerate(layer):
            edges = row[m]
            minima = [min(c+f*d for c, f, _ in edges) for d in (low, high)]
            if any(safe & (1 << f) and c+f*low == minima[0] and c+f*high == minima[1]
                   for c, f, _ in edges):
                flags |= 1 << p
            for k, value in enumerate(minima):
                delta[k] += value if p else -value
        return min(delta), max(delta), flags

    @lru_cache(None)
    def combine(state, masks):
        rows = [action(m, *state) for m in masks]
        flags = 3
        for _, _, available in rows:
            flags &= available
        return min(a for a, _, _ in rows), max(b for _, b, _ in rows), flags

    return combine


def dominates(a, b):
    # Narrower intervals preserve all previously legal prefix choices.
    return all(lo >= left and hi <= right and flags & need == need
               for (lo, hi, flags), (left, right, need) in zip(a, b, strict=True))


def frontier(updates):
    keep = {}
    for key in sorted(updates, key=lambda k: (-updates[k][0], sum(b-a for a, b, _ in k))):
        if not any(dominates(prior, key) for prior in keep):
            keep[key] = updates[key]
    return keep


def synthesize(games, choices, *, prune=True, trace=False):
    """Optimize cardinality. The terminal price is known to each policy."""
    n = len(games[0][0])
    assert games and all(len(g[0]) == n for g in games)
    start = tuple((end[1]-end[0], end[1]-end[0], 3) for _, end, _ in games)
    states = {start: (1, ())}
    widths = []
    for i in reversed(range(n)):
        transitions_at_i = [evaluate(g[0][i]) for g in games]
        updates = {}
        for state, (count, suffix) in states.items():
            for masks in choices[i]:
                prior = []
                for j, transition in enumerate(transitions_at_i):
                    entry = transition(state[j], masks)
                    required = (1 << games[j][2]) if i == 0 else 3
                    if not entry[2] & required:
                        break
                    prior.append(entry)
                else:
                    key = tuple(prior)
                    candidate = count*len(masks), (masks,)+suffix
                    if candidate > updates.get(key, (0, ())):
                        updates[key] = candidate
        states = frontier(updates) if prune and i else updates
        widths.append([len(updates), len(states)])
        if trace:
            print("layer", i+1, widths[-1], flush=True)
        for transition in transitions_at_i:
            transition.cache_clear()
    size, plan = max(states.values(), default=(0, ()))
    return dict(words=size, plan=plan, states=widths)


def solve():
    profiles = {name: transitions(k, raw["rows"], raw["final_ns"])[:3]
                for name, k, raw in panel() if k == "axis"}
    report = {}
    for mode in ("fp32", "int8", "either", "alphabet"):
        choices = [options(3, mode)]*12
        cases = {}
        for name, game in profiles.items():
            if mode != "alphabet":
                row = synthesize([game], choices, prune=False)
                cases[name] = row["words"]
        print(mode, "individual", cases, flush=True)
        tables = list(profiles.values())
        result = synthesize(tables, choices, trace=True)
        print(mode, "common", result, flush=True)
        report[mode] = dict(common=result, individual=cases)
    return report


if __name__ == "__main__":
    raw = json.dumps(solve(), indent=2)+"\n"
    if len(sys.argv) > 1:
        assert raw == Path(sys.argv[1]).read_text()
    else:
        Path("synthesis.json").write_text(raw)
