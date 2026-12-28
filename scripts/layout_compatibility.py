"""Count incompatible optima for two profiles of the same kernel chain.

Each state consists of three normalized price vectors. Only relative
prices affect later transitions. Keep the lowest offset and its count
to count zero gaps, plus the highest offset and a witness for the maximum.
"""

from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path
import random
import sys

from layout_cuts import extend, normalize
from layout_lookahead import offline, transitions


@dataclass
class Range:
    low: int
    count: int
    high: int
    word: tuple

    def merge(self, other):
        if other.low < self.low:
            self.low, self.count = other.low, other.count
        elif other.low == self.low:
            self.count += other.count
        if other.high > self.high:
            self.high, self.word = other.high, other.word


def update(dest, key, src, delta, token=()):
    candidate = Range(src.low+delta, src.count, src.high+delta, src.word+token)
    if key in dest:
        dest[key].merge(candidate)
    else:
        dest[key] = candidate


def difference(costs):
    return costs[2] - costs[0] - costs[1]


def census(profiles):
    """Third profile pays the sum for a shared decision, first two plan separately."""
    layers, exits, starts = zip(*profiles, strict=True)
    assert len(set(starts)) == 1
    source = (None, 0) if starts[0] else (0, None)
    states = {(source,)*3: Range(0, 1, 0, ())}
    words, peak = 1, 1
    for blocks in zip(*layers, strict=True):
        tokens = range(len(blocks[0][0]))
        words *= len(tokens)
        following = {}
        for state, offsets in states.items():
            for m in tokens:
                raw = [extend(t, u, m) for t, u in zip(blocks, state, strict=True)]
                delta = difference([min(x for x in pair if x is not None) for pair in raw])
                update(following, tuple(map(normalize, raw)), offsets, delta, (m,))
        states = following
        peak = max(peak, len(states))
    result = {}
    for state, offsets in states.items():
        tail = [min(x+y for x, y in zip(pair, end, strict=True) if x is not None)
                for pair, end in zip(state, exits, strict=True)]
        update(result, None, offsets, difference(tail))
    bounds = result[None]
    assert bounds.low >= 0
    costs = [offline(*args, bounds.word)[0] for args in profiles]
    assert difference(costs) == bounds.high
    compatible = bounds.count if bounds.low == 0 else 0
    return dict(words=words, conflicts=words-compatible, maximum_ns=bounds.high,
                minimum_ns=bounds.low, witness=bounds.word, prices_ns=costs, peak_states=peak)


def share_layout(first, second):
    """Choose one layout path but allow capture-specific kernels within each edge."""
    def add(a, b):
        assert [f for _, f, _ in a] == [f for _, f, _ in b]
        return tuple((c+d, f, f) for (c, f, _), (d, _, _) in zip(a, b, strict=True))
    blocks = [[[add(a, b) for a, b in zip(left, right, strict=True)]
               for left, right in zip(u, v, strict=True)]
              for u, v in zip(first[0], second[0], strict=True)]
    return blocks, tuple(x+y for x, y in zip(first[1], second[1], strict=True)), first[2]


def combine(left, right):
    """Sum raw prices before pruning parallel edges. A compromise kernel can win."""
    assert left.keys() == right.keys()
    result = {}
    for key, values in left.items():
        if key in {"shape", "skip"}:
            assert values == right[key]
            result[key] = values
        else:
            result[key] = [a+b for a, b in zip(values, right[key], strict=True)]
    return result


def compare(name, a, b):
    pair = [transitions(name, row["rows"], row["final_ns"])[:3] for row in (a, b)]
    shared = [combine(u, v) for u, v in zip(a["rows"], b["rows"], strict=True)]
    full = transitions(name, shared, a["final_ns"]+b["final_ns"])[:3]
    partial = share_layout(*pair)
    layout = census([*pair, partial])
    kernel = census([*pair, full])
    assert layout["conflicts"] <= kernel["conflicts"]
    assert layout["maximum_ns"] <= kernel["maximum_ns"]
    examples = {}
    for label in ("0", "25", "50", "100"):
        word = a["words"][label]
        assert word == b["words"][label]
        costs = [offline(*args, word)[0] for args in (*pair, partial, full)]
        assert costs[:2] == [row["decisions"][label]["optimum"]["predicted_ns"] for row in (a, b)]
        examples[label] = dict(layout_ns=difference(costs), kernel_ns=costs[3]-sum(costs[:2]))
        assert 0 <= examples[label]["layout_ns"] <= examples[label]["kernel_ns"]
    return dict(layout=layout, kernel=kernel, recorded=examples)


def check():
    """Compare with explicit enumeration, including ties and missing destinations."""
    rng = random.Random(10994)
    for _ in range(250):
        n = rng.randrange(1, 6)
        start = rng.randrange(2)
        args = [([], (rng.randrange(4), rng.randrange(4)), start) for _ in range(2)]
        for _ in range(n):
            topology = [[rng.choice([(0,), (1,), (0, 1)]) for _ in range(2)] for _ in range(2)]
            for layers, _, _ in args:
                layers.append([[tuple((rng.randrange(6), f, f) for f in out)
                                for out in row] for row in topology])
        summary = census([*args, share_layout(*args)])
        gaps = []
        for word in product(range(2), repeat=n):
            paths = [(start, 0, 0)]
            for a, b, token in zip(args[0][0], args[1][0], word, strict=True):
                paths = [(f, u+c, v+d) for p, u, v in paths
                         for (c, f, _), (d, _, _) in zip(a[p][token], b[p][token], strict=True)]
            prices = [(u+args[0][1][p], v+args[1][1][p]) for p, u, v in paths]
            gaps.append(min(map(sum, prices))-sum(map(min, zip(*prices))))
        assert summary["conflicts"] == sum(x > 0 for x in gaps)
        assert (summary["minimum_ns"], summary["maximum_ns"]) == (min(gaps), max(gaps))
    return 250


def main(folder):
    result = dict(enumerations=check(), profiles={})
    for name in ("mobile", "axis"):
        for workers in (1, 2):
            key = f"{name}-{workers}"
            pair = [json.loads((folder/f"{key}-{r}.json").read_bytes()) for r in range(2)]
            stats = compare(name, *pair)
            result["profiles"][key] = stats
            print(key, stats["layout"]["words"], *(stats[k][field] for k in ("layout", "kernel")
                                                 for field in ("conflicts", "maximum_ns")))
    Path("compatibility.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
