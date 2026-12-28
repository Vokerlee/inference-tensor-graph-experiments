"""Exact price lookahead for blockwise mixtures of measured kernel tables.

At a cut j compare observers who both know the request prefix. One
knows the whole price profile and the other knows prices only through
j+k. A failure at k is witnessed by two indistinguishable profiles.
They require incompatible commitments, or only one permits release.
"""

from bisect import bisect_left, bisect_right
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
    i, j = bisect_right(thresholds, lo), bisect_left(thresholds, hi)
    if i < j:
        for t in (thresholds[i], thresholds[j-1]):
            by_answer = {options((t, 0), pair): pair for pair in intervals}
            for p, q in product(by_answer, repeat=2):
                if (p or q) and not p & q:
                    return t, by_answer[p], by_answer[q]
    return None


def prefixes(profiles):
    """For each finite gap keep one measured-price prefix and request word."""
    start, = {s for _, _, s in profiles}
    initial = (None, 0) if start else (0, None)
    states = {initial: ((), ())}
    left = {}
    for i in range(len(profiles[0][0])-1):
        after = {}
        for price, (layers, _, _) in enumerate(profiles):
            for pair, (indices, word) in states.items():
                for m in range(len(layers[i][0])):
                    key = normalize(extend(layers[i], pair, m))
                    after.setdefault(key, (indices+(price,), word+(m,)))
        states = after
        left[i+1] = {p-q: witness for (p, q), witness in states.items()
                     if p is not None and q is not None}
    return left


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
        thresholds = sorted(left[cut])
        previous = None
        for k in range(n-cut):
            groups = observe(profiles, cut, k, right)
            for intervals, strings in groups.items():
                result = conflict(intervals, thresholds)
                if result:
                    gap, a, b = result
                    start, word = left[cut][gap]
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
                gaps=[len(l) for l in left.values()],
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
        print(key, result["depth"], max(result["gaps"]), max(result["intervals"]))
    assert len(data) == 18
    return {"enumerated_cases": audit(), "families": data}


if __name__ == "__main__":
    Path("mixtures.json").write_text(json.dumps(study(), indent=2)+"\n")
