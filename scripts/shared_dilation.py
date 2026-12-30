"""Verify aligned shared products on finite, zero-padded dilation branches."""

from collections import Counter
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import random

BASE = 6
RATES = (BASE, 2 * BASE, 3 * BASE)
TAPS = tuple(product(range(-1, 2), repeat=2))
CHANNELS = 4
SEED = 1401


def window(request, shape):
    """Return real taps only, indexed by the original filter offset."""
    rate, i, j = request
    height, width = shape
    result = {}
    for di, dj in TAPS:
        x, y = i + rate * di, j + rate * dj
        if 0 <= x < height and 0 <= y < width:
            result[di, dj] = x, y
    return result


def odd_axis(length, stride):
    """Coordinates with either one or three taps in the residue class."""
    return [
        i for i in range(length)
        if int(i >= stride) == int(i + stride < length)
    ]


def axis_map(length):
    short = odd_axis(length, 1)
    medium = odd_axis(length, 2)
    long = odd_axis(length, 3)
    assert 5 <= length <= 12
    gap = {}
    for parity in (0, 1):
        part = [i for i in short if i % 2 == parity]
        gap[parity] = part[len(part) // 2]
    targets = [i for i in short if i not in gap.values()]
    pairs = dict(zip(medium, targets, strict=True))
    assert all(abs(i - j) <= 1 for i, j in pairs.items())
    return pairs, {i: gap[i % 2] for i in long}


def static_pairs(shape):
    """Fill the rectangular complement first, then its two missing lines."""
    for x0, y0 in product(range(BASE), repeat=2):
        x_axis, y_axis = (range(r, n, BASE) for r, n in zip((x0, y0), shape))
        rows, gap_x = axis_map(len(x_axis))
        cols, gap_y = axis_map(len(y_axis))
        for i, j in product(rows, cols):
            yield ((2 * BASE, x_axis[i], y_axis[j]),
                   (BASE, x_axis[rows[i]], y_axis[cols[j]]))
        for i, j in product(gap_x, gap_y):
            x, y = i, j
            dx, dy = i - gap_x[i], j - gap_y[j]
            if dx and dy:
                assert abs(dx) == abs(dy) == 2
                if dx == dy:
                    x, y = i + dx, gap_y[j]
                else:
                    x, y = gap_x[i], j + dy
            yield ((3 * BASE, x_axis[i], y_axis[j]),
                   (BASE, x_axis[x], y_axis[y]))


def maximum_matching(odd):
    """An independent construction from physical site and tap equality."""
    lookup = {}
    for req, taps in odd.items():
        if req[0] == BASE:
            for tap, point in taps.items():
                key = tap, point
                assert key not in lookup
                lookup[key] = req
    adj = {
        req: [lookup[item] for item in taps.items() if item in lookup]
        for req, taps in odd.items() if req[0] != BASE
    }
    owners = {}

    def augment(left, seen):
        for right in adj[left]:
            if right in seen:
                continue
            seen.add(right)
            if right not in owners or augment(owners[right], seen):
                owners[right] = left
                return True
        return False

    for left in adj:
        augment(left, set())
    return len(owners)


def raw_groups(shape):
    """Solve the small anchor conflicts separately per residue class."""
    sites = list(product(*(range(n - 8 * BASE) for n in shape)))
    classes = {}
    for i, j in sites:
        group = i % BASE, j % BASE
        points = {
            (r, i + r + step * a, j + r + step * b)
            for r, step in ((BASE, 3 * BASE), (3 * BASE, BASE))
            for a, b in product(range(3), repeat=2)
        }
        assert len(points) == 18 and all((x % BASE, y % BASE) == group
                                         for _, x, y in points)
        classes.setdefault(group, []).append(points)

    def choose(candidates):
        if not candidates:
            return 0
        head, *rest = candidates
        compatible = [p for p in rest if head.isdisjoint(p)]
        return max(choose(rest), 1 + choose(compatible))

    return dict(anchors=len(sites), disjoint=sum(choose(v) for v in classes.values()))


def divide(n, d):
    sign = -1 if n < 0 else 1
    q, r = divmod(abs(n), d)
    return sign * (q + int(2 * r > d or (2 * r == d and q % 2 == 1)))


def decoded(x, step):
    """x is measured in quarter units. Return a scaled code in units."""
    return step * max(-6, min(6, divide(x, 4 * step)))


def byte(y):
    return min(127, max(-128, divide(y + 57, 128)))


def check_rounding():
    for x in range(-192, 193):
        for step in (4, 8):
            ref = max(-6, min(6, round(x / (4 * step))))
            assert decoded(x, step) == step * ref
        if abs(x) <= 112:
            assert abs(4 * decoded(x, 4) - x) <= abs(4 * decoded(x, 8) - x)
    exact = 5 + 3
    base = decoded(20, 8) + decoded(12, 8)
    changed = decoded(20, 4) + decoded(12, 8)
    assert byte(exact) == byte(base) != byte(changed)
    return dict(raw=exact, ordinary=base, separate=changed,
                ordinary_byte=byte(base), separate_byte=byte(changed))


def execute(shape, windows, odd, fixed):
    rng = random.Random(SEED)
    pixels = {}
    for point in product(*(range(n) for n in shape)):
        row = [rng.randint(-88, 88) for _ in range(CHANNELS)]
        if rng.randrange(13) == 0:
            row[0] = 192
        pixels[point] = row
    weights = {tap: [rng.randint(-7, 7) for _ in range(CHANNELS)] for tap in TAPS}
    step = {
        req: (4 if all(abs(x) <= 112 for p in taps.values() for x in pixels[p]) else 8)
        for req, taps in windows.items()
    }
    reference = {
        req: sum(
            max(-6, min(6, round(x / (4 * step[req])))) * step[req] * w
            for tap, p in taps.items() for x, w in zip(pixels[p], weights[tap])
        )
        for req, taps in windows.items()
    }
    centre = []
    for i, j in product(*(range(n) for n in shape)):
        ids = [(r, i, j) for r in RATES if (r, i, j) in odd]
        pair = next(((a, b) for a, b in combinations(ids, 2)
                     if step[a] == step[b]), None)
        if pair:
            centre.append(pair)
    same = [pair for pair in fixed if step[pair[0]] == step[pair[1]]]

    def replay(pairs, permit_split):
        shared = {}
        direct = dict(reference)
        sent = 0
        for a, b in pairs:
            assert a not in shared and b not in shared and a in odd and b in odd
            assert a[0] != b[0]
            common = set(odd[a].items()) & set(odd[b].items())
            assert len(common) == 1
            tap, point = common.pop()
            g = min(step[a], step[b])
            assert permit_split or step[a] == step[b]
            term = sum(decoded(x, g) * w for x, w in zip(pixels[point], weights[tap]))
            sent += 1
            for req in (a, b):
                shared[req] = tap, term
                for x, w in zip(pixels[point], weights[tap]):
                    old = decoded(x, step[req])
                    new = decoded(x, g)
                    assert abs(4 * new - x) <= abs(4 * old - x)
                    direct[req] += (new - old) * w
        output = {}
        for req, taps in windows.items():
            skip, value = shared.get(req, (None, 0))
            terms = [
                sum(decoded(x, step[req]) * w for x, w in zip(pixels[point], weights[tap]))
                for tap, point in taps.items() if tap != skip
            ]
            for k in range(0, len(terms), 2):
                value += sum(terms[k:k + 2])
                sent += 1
            output[req] = value
        assert output == direct
        assert permit_split or output == reference
        assert sent + len(pairs) == sum((len(taps) + 1) // 2 for taps in windows.values())
        return dict(issues=sent, saved=len(pairs),
                    changed_bytes=sum(byte(y) != byte(reference[q]) for q, y in output.items()),
                    digest=sha256(json.dumps(list(output.values())).encode()).hexdigest())

    return dict(high_steps=sum(g == 8 for g in step.values()),
                central=replay(centre, False),
                strict_fixed=replay(same, False),
                separate=replay(fixed, True), unequal=len(fixed) - len(same))


def check(shape, target, floor=None, cost=None):
    windows = {
        req: window(req, shape) for req in product(RATES, *(range(n) for n in shape))
    }
    odd = {req: taps for req, taps in windows.items() if len(taps) % 2}
    counts = Counter(req[0] for req in odd)
    triples = sum(all((r, i, j) in odd for r in RATES)
                  for i, j in product(*(range(n) for n in shape)))
    optimum = maximum_matching(odd)
    independent = sum((len(taps) + 1) // 2 for taps in windows.values())
    record = dict(shape=shape, odd=[counts[r] for r in RATES], triples=triples,
                  independent=independent, matching=optimum)
    if target is None:
        assert optimum <= counts[BASE] < len(odd) - counts[BASE]
        return record
    assert floor is None or triples == floor
    assert cost is None or independent == cost
    assert target == len(odd) - counts[BASE] == optimum
    fixed = list(static_pairs(shape))
    assert len(fixed) == optimum
    record["groups"] = raw_groups(shape)
    record["control"] = execute(shape, windows, odd, fixed)
    assert record["control"]["central"]["saved"] >= triples
    return record


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions for the routing checks")
    cases = [
        check((33, 33), 90, 9, 8847),
        check((65, 65), 2522, 841, 46671),
        check((33, 65), 456, 87),
        check((72, 72), 3600),
        check((73, 73), None),
    ]
    assert [case["groups"]["disjoint"] for case in cases[:2]] == [0, 36]
    result = dict(rates=RATES, seed=SEED, channels=CHANNELS,
                  counterexample=check_rounding(), cases=cases)
    Path("shared-dilation.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
