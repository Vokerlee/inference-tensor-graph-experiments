"""Bounds against every fixed scalar price mixture, including favorable ties.

Inputs have two path costs and a shared action set. Search for short
certificates on actual words, never extrapolate from sampled averages.
"""

from fractions import Fraction
from itertools import product
import json
from pathlib import Path
import random
import sys

from layout_budgets import frontier, offline
from layout_hidden import combine


ZERO, HALF, ONE = Fraction(0), Fraction(1, 2), Fraction(1)


def supported(points):
    """For each Pareto price pair find its closed interval of optimal weights."""
    left, right = points[0][0], points[-1][1]
    result = []
    for x, y in points:
        lo, hi = ZERO, ONE
        for a, b in points:
            # y + w*(x-y) <= b + w*(a-b)
            slope = (x-y)-(a-b)
            if slope > 0:
                hi = min(hi, Fraction(b-y, slope))
            if slope < 0:
                lo = max(lo, Fraction(b-y, slope))
            if lo > hi:
                break
        if lo <= hi:
            result.append((lo, hi, max(x-left, y-right)))
    return result


def intervals(args, word):
    layers, terminal, start = args
    paths = {start: [(0, 0)]}
    for table, m in zip(layers, word, strict=True):
        new = {}
        for p, points in paths.items():
            for a, b, f, _ in table[p][m]:
                new.setdefault(f, []).extend((x+a, y+b) for x, y in points)
        paths = {p: frontier(candidates) for p, candidates in new.items()}
    return supported(frontier((x+terminal[p][0], y+terminal[p][1])
                              for p, points in paths.items() for x, y in points))


def segment(candidates, budget):
    # The supported pairs are ordered by increasing first price, decreasing
    # second price. Their intersections with an axis-aligned box are consecutive.
    pieces = sorted((lo, hi) for lo, hi, cost in candidates if cost <= budget)
    if not pieces:
        return None
    left, right = pieces[0]
    for lo, hi in pieces[1:]:
        assert lo <= right
        right = max(right, hi)
    return left, right


def common(rows, budget):
    """Return a common interval or a witness of at most two words."""
    left, right = ZERO, ONE
    first = last = None
    for word, row in rows.items():
        feasible = segment(row, budget)
        if feasible is None:
            return None, [word]
        lo, hi = feasible
        if lo > left:
            left, first = lo, word
        if hi < right:
            right, last = hi, word
        if left > right:
            return None, [first, last]
    return (left, right), []


def threshold(rows):
    costs = sorted({c for row in rows.values() for _, _, c in row})
    low, high = 0, len(costs)-1
    while low < high:
        m = (low+high)//2
        if common(rows, costs[m])[0] is None:
            low = m+1
        else:
            high = m
    value = costs[low]
    feasible = common(rows, value)[0]
    proof = common(rows, value-1)[1]
    assert feasible and proof and len(proof) <= 2
    return value, feasible, proof


def worst_word(args, weight, prefer):
    """Maximum regret of a fixed offline scalar optimizer with fixed tie order.

    Normalize the pair prices of its best paths into each layout. For
    each normalized state retain the worst difference to any competing
    prefix ending at q in each profile j. The competitor can finish on
    any path and hence implicitly realizes the offline optimum.
    """
    layers, terminal, start = args
    a = weight.numerator
    b = weight.denominator-a

    def key(cost):
        return a*cost[0]+b*cost[1], cost[prefer], cost[1-prefer]

    first = tuple((0, 0) if p == start else None for p in (0, 1))
    states = {first: {(j, start): (0, ()) for j in (0, 1)}}
    peak = 1
    for layer in layers:
        following = {}
        for state, offsets in states.items():
            for m in range(len(layer[0])):
                candidates = [[], []]
                for p, pair in enumerate(state):
                    if pair is not None:
                        for x, y, f, _ in layer[p][m]:
                            candidates[f].append((pair[0]+x, pair[1]+y))
                best = [min(group, key=key) if group else None for group in candidates]
                shift = next(pair for pair in best if pair is not None)
                normalized = tuple((p[0]-shift[0], p[1]-shift[1]) if p else None for p in best)
                update = following.setdefault(normalized, {})
                for (j, q), (delta, word) in offsets.items():
                    for edge in layer[q][m]:
                        dest = j, edge[2]
                        score = delta+shift[j]-edge[j]
                        if dest not in update or update[dest][0] < score:
                            update[dest] = score, word+(m,)
        states = following
        peak = max(peak, len(states))
    result = []
    for state, offsets in states.items():
        paid = min(((p[0]+terminal[k][0], p[1]+terminal[k][1])
                    for k, p in enumerate(state) if p is not None), key=key)
        result.extend((delta+paid[j]-terminal[q][j], word, j)
                      for (j, q), (delta, word) in offsets.items())
    value, word, profile = max(result)
    return dict(cost=value, word=word, profile=profile, peak=peak,
                weight=str(weight), prefer=prefer)


def favorable(args, weight):
    """Exact worst loss when the planner can break each tie after seeing the word.

    Keep all nondominated scalar minimizers per ending layout. Prefixes
    differing by a common translation have the same continuation effects.
    For equal normalized optima only maximal pairs of offsets can matter
    against an adversarial word.
    """
    layers, terminal, start = args
    a = weight.numerator
    b = weight.denominator-a

    def tied(points):
        if not points:
            return ()
        score = min(a*x+b*y for x, y in points)
        return frontier((x, y) for x, y in points if a*x+b*y == score)

    first = tuple(((0, 0),) if p == start else () for p in (0, 1))
    independent = tuple((0, 0) if p == start else None for p in (0, 1))
    states = {(first, independent): {(0, 0): ()}}
    peak = 1
    for layer in layers:
        following = {}
        for (tracks, ref), offsets in states.items():
            for m in range(len(layer[0])):
                paths, prices = [[], []], [[], []]
                for p, points in enumerate(tracks):
                    if not points:
                        continue
                    for x, y, f, _ in layer[p][m]:
                        paths[f].extend((u+x, v+y) for u, v in points)
                        prices[f].append((ref[p][0]+x, ref[p][1]+y))
                best = [tied(row) for row in paths]
                sx, sy = next(row[0] for row in best if row)
                normalized = tuple(tuple((x-sx, y-sy) for x, y in row) for row in best)
                bx = min(x for group in prices for x, _ in group)
                by = min(y for group in prices for _, y in group)
                reference = tuple((min(x for x, _ in row)-bx, min(y for _, y in row)-by)
                                  if row else None for row in prices)
                update = following.setdefault((normalized, reference), {})
                for (x, y), word in offsets.items():
                    update[x+sx-bx, y+sy-by] = word+(m,)
        states = {}
        for state, offsets in following.items():
            keep = frontier((-x, -y) for x, y in offsets)
            states[state] = {(-x, -y): offsets[-x, -y] for x, y in keep}
        peak = max(peak, sum(map(len, states.values())))
    choices = []
    for (tracks, ref), offsets in states.items():
        end = tied([(x+terminal[f][0], y+terminal[f][1])
                    for f, row in enumerate(tracks) for x, y in row])
        left, right = [min(v[j]+terminal[p][j] for p, v in enumerate(ref) if v is not None)
                       for j in (0, 1)]
        for (x, y), word in offsets.items():
            cost = min(max(x+u-left, y+v-right) for u, v in end)
            choices.append((cost, word))
    value, word = max(choices)
    return dict(cost=value, word=word, peak=peak, weight=str(weight), prefer="favorable")


def certificate(args, known, limit=21):
    floor = known["full_lower"]
    rows = {}
    tested = {}

    def add(word):
        word = tuple(word)
        if word not in rows:
            rows[word] = intervals(args, word)
            assert offline(*args, word)[0] <= floor

    add(known["witness"])
    for game in known["horizons"]:
        add(game["witness"])
    queue = [HALF, ZERO, ONE]
    for _ in range(limit):
        if not queue:
            break
        weight = queue.pop(0)
        if weight in tested:
            continue
        tests = [worst_word(args, weight, p) for p in (0, 1)]
        tests.append(favorable(args, weight))
        assert tests[-1]["cost"] <= min(r["cost"] for r in tests[:-1])
        tested[weight] = tests
        for test in tests:
            add(test["word"])
        lower, (lo, hi), proof = threshold(rows)
        best = min((item for pair in tested.values() for item in pair), key=lambda t: t["cost"])
        assert floor <= lower <= best["cost"]
        if lower == best["cost"]:
            break
        # The favorable oracle excludes its current weight at this
        # threshold. Retry inside the new interval, even if a later
        # threshold makes a previously tried weight feasible again.
        middle = Fraction(lo.numerator+hi.numerator, lo.denominator+hi.denominator)
        queue = list(dict.fromkeys(w for w in [middle, lo, hi] if w not in tested))
    witnesses = []
    for word in proof:
        span = segment(rows[word], lower-1)
        witnesses.append(dict(word=word, span=None if span is None else list(map(str, span)),
                              best_supported=min(c for _, _, c in rows[word]),
                              attainable=offline(*args, word)[0]))
    return dict(full=floor, lower=lower, upper=best["cost"], policy=best,
                half=tested[HALF], tries=len(tested), words=len(rows), proof=witnesses)


def verify():
    """Compare with explicit enumeration at exact breakpoints and interior weights."""
    rng = random.Random(27389)
    checks = 0
    for n in range(1, 5):
        for _ in range(20):
            def actions():
                return [(rng.randrange(10), rng.randrange(10), rng.randrange(2), k)
                        for k in range(rng.randrange(1, 4))]
            layers = [[[actions(), actions()] for _ in range(2)] for _ in range(n)]
            terminal = [(rng.randrange(6), rng.randrange(6)) for _ in range(2)]
            start = rng.randrange(2)
            args = layers, terminal, start
            paths, rows = {}, {}
            for word in product(range(2), repeat=n):
                states = [(start, 0, 0)]
                for layer, m in zip(layers, word, strict=True):
                    states = [(f, x+a, y+b) for p, x, y in states for a, b, f, _ in layer[p][m]]
                candidates = [(x+terminal[p][0], y+terminal[p][1]) for p, x, y in states]
                u, v = map(min, zip(*candidates))
                paths[word] = [(x-u, y-v) for x, y in candidates]
                rows[word] = intervals(args, word)
            target, _, proof = threshold(rows)
            assert threshold({w: rows[w] for w in proof})[0] == target
            breaks = sorted({t for row in rows.values() for lo, hi, _ in row for t in (lo, hi)})
            observed = []
            for t in breaks+[(x+y)/2 for x, y in zip(breaks, breaks[1:])]:
                def score(pair):
                    return t*pair[0]+(1-t)*pair[1]

                opt = {}
                for word, pairs in paths.items():
                    least = min(map(score, pairs))
                    opt[word] = [p for p in pairs if score(p) == least]
                observed.append(max(min(map(max, pairs)) for pairs in opt.values()))
                assert favorable(args, t)["cost"] == observed[-1]
                for j in (0, 1):
                    direct = max(max(min(pairs, key=lambda p: (p[j], p[1-j])))
                                 for pairs in opt.values())
                    assert worst_word(args, t, j)["cost"] == direct
                    checks += 1
            assert min(observed) == target
    return checks


def main(root):
    folder = root/"2026-12-28-layout-lookahead"/"replay"
    archive = json.loads((root/"2026-12-28-layout-dispatch"/"hidden"/"hidden.json").read_bytes())
    report = dict(oracle_checks=verify(), profiles={})
    for key, known in archive["profiles"].items():
        name, workers, kind = key.split("-")
        pair = [json.loads((folder/f"{name}-{workers}-{j}.json").read_bytes()) for j in range(2)]
        args = combine(name, pair, kind == "kernel")
        result = certificate(args, known)
        print(key, result["full"], result["lower"], result["upper"], result["tries"], flush=True)
        report["profiles"][key] = result
    Path("mixtures.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main(Path("reports/statistics"))
