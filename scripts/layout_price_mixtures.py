"""Exact price lookahead for blockwise mixtures of measured kernel tables.

At a cut j compare observers who both know the request prefix. One
knows the whole price profile and the other knows prices only through
j+k. A failure at k is witnessed by two indistinguishable profiles.
They require incompatible commitments, or only one permits release.
"""

from itertools import product
import json
from pathlib import Path
import random

from layout_advance import datasets
from layout_cuts import extend, normalize
from layout_lookahead import step


def propagate(table, interval):
    values = [step(table, m, d) for m in range(len(table[0])) for d in interval]
    return min(values), max(values)


def options(pair, interval):
    """Bit mask of exits safe for every future request."""
    t = pair[0]-pair[1]
    return int(t <= interval[0]) + 2*int(t >= interval[1])


def conflict(intervals, thresholds):
    """Find a reachable prefix at which choosing and waiting both fail."""
    lo, hi = min(a for a, _ in intervals), max(b for _, b in intervals)
    # No single decision works if lo < t < hi. A fully informed
    # dispatcher can act for at least one profile if t <= max(a)
    # or t >= min(b). Test just the extreme reachable t on this open set.
    for t in thresholds.range(lo, hi):
        by_answer = {options((t, 0), pair): pair for pair in intervals}
        for p, q in product(by_answer, repeat=2):
            if (p or q) and not p & q:
                return t, by_answer[p], by_answer[q]
    return None


def lowbit(x):
    return (x & -x).bit_length()-1


class Reachable:
    """Bit base+x marks gap x. Store the reflected set too for decreasing maps."""

    def __init__(self, base):
        self.base = base
        self.pos = self.neg = 0
        self.single = set()

    def insert(self, pair):
        p, q = pair
        if None in pair:
            self.single.add(int(p is None))
        else:
            self.pos |= 1 << (self.base+p-q)
            self.neg |= 1 << (self.base+q-p)

    def range(self, low, high):
        """Return the two extreme gaps strictly between low and high."""
        if not self.pos:
            return ()
        i, j = max(0, self.base+low+1), min(self.pos.bit_length(), self.base+high)
        if i >= j:
            return ()
        values = (self.pos >> i) & ((1 << (j-i))-1)
        if not values:
            return ()
        return (i+lowbit(values)-self.base, i+values.bit_length()-1-self.base)

    def transfer(self, table, m, dest):
        for f in sorted(self.single):
            pair = (None, 0) if f else (0, None)
            dest.insert(extend(table, pair, m))
        if not self.pos:
            return
        left = lowbit(self.pos)-self.base
        right = self.pos.bit_length()-1-self.base
        a = extend(table, (left, 0), m)
        b = extend(table, (right, 0), m)
        dest.insert(a)
        dest.insert(b)
        if None in a or a[0]-a[1] == b[0]-b[1]:
            return
        # The difference of two minima has a single linear part of
        # slope +/-1. On that part y = sign*x + delta. Clip outside.
        costs = [{f: min(c for c, g, _ in row[m] if g == f) for f in (0, 1)
                  if any(g == f for _, g, _ in row[m])} for row in table]
        increasing = a[0]-a[1] < b[0]-b[1]
        delta = costs[int(not increasing)][0]-costs[int(increasing)][1]
        lo, hi = sorted((a[0]-a[1], b[0]-b[1]))
        pos, neg = (self.pos, self.neg) if increasing else (self.neg, self.pos)
        keep = (1 << (hi-lo+1))-1
        dest.pos |= ((pos >> (self.base+lo-delta)) & keep) << (dest.base+lo)
        dest.neg |= ((neg >> (self.base-hi+delta)) & keep) << (dest.base-hi)


def prefixes(profiles):
    start, = {s for _, _, s in profiles}
    front = Reachable(0)
    front.single.add(start)
    left = {0: front}
    for i in range(len(profiles[0][0])-1):
        costs = [c for layers, _, _ in profiles for row in layers[i]
                 for edges in row for c, _, _ in edges]
        layer = Reachable(left[i].base + max(costs)-min(costs))
        for layers, _, _ in profiles:
            for m in range(len(layers[i][0])):
                left[i].transfer(layers[i], m, layer)
        left[i+1] = layer
    return left


def recover(left, profiles, cut, gap):
    """Choose one predecessor at each cut by binary search on attainable gaps."""
    prices, requests = [], []
    target = gap, None
    for i in reversed(range(cut)):
        before = left[i]
        for q, (layers, _, _) in enumerate(profiles):
            for m in range(len(layers[i][0])):
                def output(x, single=None):
                    pair = (x, 0) if single is None else ((None, 0) if single else (0, None))
                    a, b = extend(layers[i], pair, m)
                    return (None, int(a is None)) if None in (a, b) else (a-b, None)

                for f in sorted(before.single):
                    if output(None, f) == target:
                        target = None, f
                        break
                else:
                    if not before.pos:
                        continue
                    a = lowbit(before.pos)-before.base
                    b = before.pos.bit_length()-1-before.base
                    if output(a) != target:
                        if target[0] is None or output(a)[0] is None:
                            continue
                        rising = output(a)[0] < output(b)[0]
                        while a < b:
                            mid = (a+b)//2
                            probe = output(mid)[0]
                            if (probe < target[0] if rising else probe > target[0]):
                                a = mid+1
                            else:
                                b = mid
                        available = before.pos >> (before.base+a)
                        if not available:
                            continue
                        a += lowbit(available)
                        if output(a) != target:
                            continue
                    target = a, None
                requests.append(m)
                prices.append(q)
                break
            else:
                continue
            break
        else:
            raise AssertionError("Missing predecessor")
    assert target == (None, profiles[0][2])
    return tuple(reversed(prices)), tuple(reversed(requests))


def suffixes(profiles):
    """Group unknown price strings by attainable premium endpoints."""
    n = len(profiles[0][0])
    right = {}
    for i in reversed(range(1, n)):
        attainable = {}
        for price, (layers, terminal, _) in enumerate(profiles):
            delta = terminal[1] - terminal[0]
            tail = right[i+1] if i+1 < n else {(delta, delta): ()}
            for key, suffix in tail.items():
                value = propagate(layers[i], key)
                attainable.setdefault(value, (price,)+suffix)
        right[i] = attainable
    return right


def observe(profiles, cut, k, right):
    """Group equal sets even if their visible price prefixes differ."""
    groups = {frozenset(right[cut+k]): right[cut+k]}
    for i in reversed(range(cut, cut+k)):
        following = {}
        for price, (layers, _, _) in enumerate(profiles):
            for tails in groups.values():
                result = {}
                for interval, suffix in tails.items():
                    value = propagate(layers[i], interval)
                    result.setdefault(value, (price,)+suffix)
                if len(result) > 1:
                    following.setdefault(frozenset(result), result)
        groups = following
    return groups


def compute(profiles):
    left = prefixes(profiles)
    right = suffixes(profiles)
    n = len(profiles[0][0])
    need, witnesses = [], []
    for cut in range(1, n):
        thresholds = left[cut]
        previous = None
        for k in range(n-cut):
            groups = observe(profiles, cut, k, right)
            for intervals, strings in groups.items():
                result = conflict(intervals, thresholds)
                if result:
                    gap, a, b = result
                    start, word = recover(left, profiles, cut, gap)
                    x, y = strings[a], strings[b]
                    assert x[:k] == y[:k]
                    previous = dict(cut=cut, visible=k, prefix=start, requests=word,
                                    gap=gap, suffixes=[x, y], ranges=[a, b],
                                    safe=[options((gap, 0), z) for z in (a, b)])
                    break
            else:
                need.append(k)
                break
        else:
            need.append(n-cut)
        if previous is not None:
            witnesses.append(previous)
            assert previous["visible"] == need[-1]-1
    return dict(depth=need, witnesses=witnesses,
                gaps=[left[j].pos.bit_count() for j in range(1, n)],
                intervals=[len(right[i]) for i in range(1, n)])


def exhaustive(profiles):
    """Enumerate profiles and words. Intersect all optimal exit sets."""
    n = len(profiles[0][0])
    answers = {}
    for ids in product(range(len(profiles)), repeat=n):
        layers = [profiles[q][0][i] for i, q in enumerate(ids)]
        terminal, start = profiles[ids[-1]][1:]
        for word in product(*(range(len(t[0])) for t in layers)):
            paths = [((start,), 0)]
            for table, m in zip(layers, word, strict=True):
                paths = [(route+(f,), v+c) for route, v in paths
                         for c, f, _ in table[route[-1]][m]]
            scored = [(v+terminal[r[-1]], r) for r, v in paths]
            opt = min(scored)[0]
            for j in range(1, n):
                key = (j, ids, word[:j])
                answers.setdefault(key, {0, 1}).intersection_update(
                    r[j] for v, r in scored if v == opt)
    need = []
    for j in range(1, n):
        for k in range(n-j+1):
            classes = {}
            for (cut, ids, prefix), winners in answers.items():
                if cut == j:
                    classes.setdefault((ids[:j+k], prefix), []).append(winners)
            if all(not any(group) or set.intersection(*group) for group in classes.values()):
                need.append(k)
                break
    return need


def audit_prices(profiles):
    """Check all reachable gaps and witness prefixes against explicit sets."""
    start = profiles[0][2]
    states = {(None, 0) if start else (0, None)}
    for j, layer in prefixes(profiles).items():
        if j:
            states = {normalize(extend(tables[j-1], pair, m))
                      for pair in states for tables, _, _ in profiles
                      for m in range(len(tables[j-1][0]))}
        expected = Reachable(layer.base)
        for pair in states:
            expected.insert(pair)
        assert vars(layer) == vars(expected)
    for record in compute(profiles)["witnesses"]:
        prices = (None, 0) if start else (0, None)
        for i, (q, m) in enumerate(zip(record["prefix"], record["requests"], strict=True)):
            prices = extend(profiles[q][0][i], prices, m)
        assert prices[0]-prices[1] == record["gap"]


def audit():
    rng = random.Random(7731206)

    def edges():
        return [(rng.randrange(4), f, f) for f in rng.choice([(0,), (1,), (0, 1)])]

    cases = 0
    for n in range(2, 6):
        for _ in range(30):
            start = rng.randrange(2)
            models = [([[[edges(), edges()] for _ in range(2)] for _ in range(n)],
                       (rng.randrange(3), rng.randrange(3)), start) for _ in range(2)]
            audit_prices(models)
            assert exhaustive(models) == compute(models)["depth"]
            cases += 1
    return cases


def families():
    for key, group in datasets():
        if not key.endswith("-all"):
            continue
        model = key.split("-")[0]
        for host in ("original", "later", "both"):
            for threads in ("1", "2", "both"):
                part = {k: v for k, v in group.items()
                        if (host == "both" or k.startswith("later-") == (host == "later"))
                        and (threads == "both" or k.split("-")[-2] == threads)}
                yield f"{model}-{host}-{threads}", part


def study():
    data = {}
    for key, group in families():
        result = compute(list(group.values()))
        result["sources"] = list(group)
        data[key] = result
        print(key, result["depth"], max(result["gaps"]), max(result["intervals"]), flush=True)
    assert len(data) == 18
    return {"enumerated_cases": audit(), "families": data}


if __name__ == "__main__":
    Path("mixtures.json").write_text(json.dumps(study(), indent=2)+"\n")
