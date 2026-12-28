"""Identify the future precision bits that must be published before each block.

An advance notice is a fixed deadline for one bit. A known profile can
choose its own actions, but all selected profiles share the same deadlines.
Masks have independent bits. All words are legal.
"""

from collections import defaultdict
from functools import cache
from itertools import product
import json
from pathlib import Path

from layout_cuts import frontiers
from layout_lookahead import step, transitions


def insert(items, support, pair):
    if any(key & support == key for key in items):
        return
    for key in [key for key in items if key & support == support]:
        del items[key]
    items[support] = pair


def differences(layers, terminal, start):
    """Emit every inclusion-minimal support forcing opposite exits at a cut."""
    n = len(layers)
    size = len(layers[0][0])
    width = size.bit_length()-1
    assert 1 << width == size
    left, _ = frontiers(layers, start, terminal)
    d = terminal[1] - terminal[0]
    tails = {(d, d): {0: ((), ())}}
    for cut in reversed(range(1, n)):
        table = layers[cut]
        choices = range(size)
        values = {u for key in tails for u in key}
        moves = {(u, m): step(table, m, u) for u, m in product(values, choices)}
        active = defaultdict(dict)
        for (u, v), supports in tails.items():
            for a, b in product(choices, repeat=2):
                k = moves[u, a], moves[v, b]
                changed = (a ^ b) << (width*cut)
                for key, (x, y) in supports.items():
                    insert(active[k], key | changed, ((a,)+x, (b,)+y))
        tails = active
        minimal = {}
        for (u, v), supports in tails.items():
            if u >= v:
                continue
            prefix = next((w for p, w in left[cut].items()
                           if None not in p and u < p[0]-p[1] < v), None)
            if prefix is not None:
                for key, (x, y) in supports.items():
                    insert(minimal, key, (prefix+x, prefix+y))
        for key, pair in sorted(minimal.items()):
            bits = tuple(j for j in range(width*cut, width*n) if key >> j & 1)
            assert bits
            yield cut, bits, pair


def best_calendar(width, n, constraints):
    """Minimize the sum of lead distances, then the number of early bits."""
    def score(calendar):
        ahead = [1+i//width-value for i, value in enumerate(calendar)]
        return sum(ahead), sum(x > 0 for x in ahead), calendar

    @cache
    def solve(calendar):
        for cut, bits in constraints:
            if all(calendar[j] > cut for j in bits):
                return min((solve(calendar[:j]+(cut,)+calendar[j+1:]) for j in bits),
                           key=score)
        return calendar

    normal = tuple(1+j//width for j in range(width*n))
    result = solve(normal)
    early = [[1+j//width, j%width, t] for j, t in enumerate(result) if t != normal[j]]
    peak = max(sum(t <= i < j for j, _, t in early) for i in range(1, n+1))
    h = max((j-t for j, _, t in early), default=0)
    return dict(deadlines=early, lead=score(result)[0], peak=peak, h=h,
                uniform=width*sum(min(h, i) for i in range(n)))


def analyze(profiles):
    witnesses = {}
    seen = set()
    for name, (layers, terminal, start) in profiles.items():
        seen.add((len(layers[0][0]).bit_length()-1, len(layers)))
        for cut, bits, pair in differences(layers, terminal, start):
            witnesses.setdefault((cut, bits), dict(cut=cut, bits=bits, source=name, words=pair))
    (width, n), = seen
    keys = sorted(witnesses, key=lambda a: (a[0], len(a[1]), a[1]))
    keep = []
    for cut, bits in keys:
        if not any(set(b).issubset(bits) for _, b in keep):
            keep.append((cut, bits))
    return dict(**best_calendar(width, n, keep), width=width, n=n,
                witnesses=[witnesses[k] for k in keep])


def datasets():
    root = Path("reports/statistics")
    for model in ("axis", "mobile"):
        groups = {}
        for path in sorted((root / "2026-12-28-layout-lookahead/replay").glob(model+"-*.json")):
            item = json.loads(path.read_text())
            groups[path.stem] = transitions(model, item["rows"], item["final_ns"])[:3]
        assert len(groups) == 4
        for key, entry in groups.items():
            yield key, {key: entry}
        yield model+"-pooled", groups.copy()
        for path in sorted((root / "2026-12-28-layout-dispatch/chronology").glob(model+"-*.json")):
            for i, item in enumerate(json.loads(path.read_text())["captures"]):
                name = f"later-{path.stem}-{i}"
                game = transitions(model, item["rows"], item["final_ns"])[:3]
                yield name, {name: game}
                groups[name] = game
        assert len(groups) == 16
        yield model+"-all", groups


if __name__ == "__main__":
    data = {}
    for key, inputs in datasets():
        r = analyze(inputs)
        data[key] = r
        print(key, r["h"], r["lead"], r["uniform"], r["peak"], len(r["deadlines"]))
    Path("advance.json").write_text(json.dumps(data, indent=2)+"\n")
