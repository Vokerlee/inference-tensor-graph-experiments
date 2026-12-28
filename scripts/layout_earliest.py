"""Earliest irrevocable decisions and exact delay histograms for binary layouts."""

import json
import random
import sys
from collections import Counter
from itertools import product
from pathlib import Path

from layout_cuts import extend
from layout_lookahead import extrema, step, transitions


def decide(layers, bounds, i, state, window, last=False):
    """Return a uniformly optimal transition, or request one more mask."""
    if not window:
        return None
    low, high = bounds[i + len(window)]
    for j in reversed(range(1, len(window))):
        low, high = sorted(step(layers[i+j], window[j], d) for d in (low, high))
    edges = layers[i][state][window[0]]
    for c, f, k in reversed(edges) if last else edges:
        if all(c + f*d <= t + g*d for d in (low, high) for t, g, _ in edges):
            return c, f, k
    return None


def census(layers, terminal, start, last=False):
    """Count complete input words without expanding unobserved completions."""
    n = len(layers)
    bounds = extrema(layers, terminal)
    masks = range(len(layers[0][0]))
    total = len(masks)**n
    current = Counter({(start, (), 0): 1})
    by_cut, tests = [], 0
    for i in range(n):
        following, delay = Counter(), Counter()
        for (p, carry, peak), count in current.items():
            stack = [carry]
            while stack:
                window = stack.pop()
                tests += 1
                edge = decide(layers, bounds, i, p, window, last)
                if edge is None:
                    assert i + len(window) < n
                    stack.extend(window + (m,) for m in masks)
                    continue
                _, f, _ = edge
                h = len(window) - 1
                following[f, window[1:], max(peak, h)] += count
                delay[h] += count * len(masks)**(n-i-len(window))
        assert delay.total() == total
        by_cut.append(dict(sorted(delay.items())))
        current = following
    peaks = Counter()
    for (_, carry, peak), count in current.items():
        assert not carry
        peaks[peak] += count
    assert peaks.total() == total
    return dict(words=total, peak=dict(sorted(peaks.items())), cuts=by_cut, tests=tests)


def oracle(layers, terminal, start):
    """Intersect optimal layouts across every completion of every prefix."""
    n = len(layers)
    masks = range(len(layers[0][0]))
    source = (0, None) if start == 0 else (None, 0)
    common = {}
    optima = {}
    for word in product(masks, repeat=n):
        left = [source]
        for table, m in zip(layers, word, strict=True):
            left.append(extend(table, left[-1], m))
        right = terminal
        for i in reversed(range(n)):
            values = [(v + right[f], f) for f, v in enumerate(left[i+1]) if v is not None]
            best = min(values)[0]
            layouts = {f for t, f in values if t == best}
            for j in range(i+1, n+1):
                common.setdefault((i, word[:j]), {0, 1}).intersection_update(layouts)
            right = extend(layers[i], right, word[i], True)
        optima[word] = right[start]
    bounds = extrema(layers, terminal)
    peaks, cuts = Counter(), [Counter() for _ in layers]
    for word, optimum in optima.items():
        j = peak = 0
        for i in range(n):
            j = next(end for end in range(max(j, i+1), n+1) if common[i, word[:end]])
            peak = max(peak, j-i-1)
            cuts[i][j-i-1] += 1
        peaks[peak] += 1
        for last in (False, True):
            seen, cost, p = 0, 0, start
            lower = 0
            for i in range(n):
                lower = next(end for end in range(max(lower, i+1), n+1)
                             if common[i, word[:end]])
                while (edge := decide(layers, bounds, i, p, word[i:seen], last)) is None:
                    seen += 1
                    assert seen <= n
                assert seen == lower
                c, p, _ = edge
                cost += c
            assert cost + terminal[p] == optimum
    for last in (False, True):
        got = census(layers, terminal, start, last)
        assert got["peak"] == peaks and got["cuts"] == cuts
    return len(optima)


def verify():
    rng = random.Random(4901)
    words = 0
    for n in range(2, 8):
        for _ in range(64):
            def edges():
                outputs = rng.choice([(0,), (1,), (0, 1), (0, 1)])
                return tuple((rng.randrange(5), f, f) for f in outputs)
            layers = [[[edges(), edges()] for _ in range(2)] for _ in range(n)]
            words += oracle(layers, (rng.randrange(3), rng.randrange(3)), rng.randrange(2))
    return words


def main(folder):
    results = {"checked_words": verify()}
    for path in sorted(folder.glob("*.json")):
        record = json.loads(path.read_bytes())
        name = path.stem.split("-")[0]
        args = transitions(name, record["rows"], record["final_ns"])[:3]
        row = census(*args)
        assert max(row["peak"]) == record["h"]
        assert row["cuts"] == census(*args, last=True)["cuts"]
        results[path.stem] = row
        print(path.stem, row["peak"], row["tests"])
    assert len(results) == 9
    Path("earliest.json").write_text(json.dumps(results, indent=2)+"\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
