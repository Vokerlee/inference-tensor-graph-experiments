"""Minimax kernel selection for two hidden cost profiles and a bounded preview.

A frontier lists the minimal pairs of excess budgets that one deterministic
policy can satisfy. Each profile is fixed over the whole word. Costs and
profile identity are never observed. No probabilities are assumed.
"""

from functools import cache, lru_cache
from itertools import product


def frontier(items):
    """Union of upward closures, sorted by increasing first coordinate."""
    result = []
    for x, y in sorted(items):
        if not result or y < result[-1][1]:
            result.append((x, y))
    return tuple(result)


def intersect(a, b):
    """Meet both guarantees. A new point is possible only at a breakpoint."""
    i = j = 0
    result = []
    while i < len(a) or j < len(b):
        if j == len(b) or (i < len(a) and a[i][0] <= b[j][0]):
            x = a[i][0]
        else:
            x = b[j][0]
        if i < len(a) and a[i][0] == x:
            i += 1
        if j < len(b) and b[j][0] == x:
            j += 1
        if i and j:
            y = max(a[i-1][1], b[j-1][1])
            if not result or y < result[-1][1]:
                result.append((x, y))
    return tuple(result)


def price(points, paid=(0, 0)):
    return min(max(x+paid[0], y+paid[1]) for x, y in points)


def offline(layers, terminal, start, word):
    """Independent clairvoyant lower bound for a single observed word."""
    paths = {start: ((0, 0),)}
    for table, token in zip(layers, word, strict=True):
        candidates = {}
        for p, points in paths.items():
            for a, b, f, _ in table[p][token]:
                candidates.setdefault(f, []).extend((x+a, y+b) for x, y in points)
        paths = {f: frontier(items) for f, items in candidates.items()}
    final = frontier((x+terminal[f][0], y+terminal[f][1])
                     for f, points in paths.items() for x, y in points)
    lo, hi = final[0][0], final[-1][1]
    return price(final, (-lo, -hi)), (lo, hi), len(final)


def game(layers, terminal, start, h, *, close_gap=False, emit=None):
    """Use one normalized prefix DP for each of the two offline baselines."""
    n = len(layers)
    alphabet = range(len(layers[0][0]))
    source = ((0, 0), None) if start == 0 else (None, (0, 0))
    peak = 0

    @cache
    def advance(i, u, token):
        values = [[], []]
        for p, prefix in enumerate(u):
            if prefix is not None:
                for a, b, f, _ in layers[i][p][token]:
                    values[f].append((prefix[0]+a, prefix[1]+b))
        left = min(x for group in values for x, _ in group)
        right = min(y for group in values for _, y in group)
        v = tuple((min(x for x, _ in group)-left, min(y for _, y in group)-right)
                  if group else None for group in values)
        return v, left, right

    def choices(i, p, u, visible):
        v, left, right = advance(i, u, visible[0])
        for a, b, f, k in layers[i][p][visible[0]]:
            yield a-left, b-right, f, k, v, worst(i+1, f, v, visible[1:])

    def responses(i, p, u, pending):
        need = min(n-i, h+1)-len(pending)
        for extra in product(alphabet, repeat=need):
            visible = pending+extra
            yield visible, frontier((a+x, b+y)
                                    for a, b, _, _, _, points in choices(i, p, u, visible)
                                    for x, y in points)

    @cache
    def worst(i, p, u, pending):
        nonlocal peak
        if i == n:
            optimum = [min(w[k]+terminal[q][k] for q, w in enumerate(u) if w is not None)
                       for k in range(2)]
            return ((terminal[p][0]-optimum[0], terminal[p][1]-optimum[1]),)
        points = None
        for _, child in responses(i, p, u, pending):
            points = child if points is None else intersect(points, child)
        peak = max(peak, len(points))
        return points

    points = worst(0, start, source, ())
    value = price(points)
    # Reconstruct a tight path in the perfect-information request game.
    # After an adversarial reveal both budgets must be met by one kernel.
    p, u, pending, paid = start, source, (), (0, 0)
    word, route = [], []
    for i in range(n):
        visible, result = max(responses(i, p, u, pending),
                              key=lambda row: price(row[1], paid))
        assert price(result, paid) == value
        decision = min(choices(i, p, u, visible),
                       key=lambda c: price(c[-1], (paid[0]+c[0], paid[1]+c[1])))
        a, b, p, kernel, u, suffix = decision
        paid = paid[0]+a, paid[1]+b
        assert price(suffix, paid) == value
        pending = visible[1:]
        word.append(visible[0])
        route.append(kernel)
    floor, reference, width = offline(layers, terminal, start, word)
    costs = [0, 0]
    p = start
    for table, token, kernel in zip(layers, word, route, strict=True):
        (a, b, p, _), = [edge for edge in table[p][token] if edge[3] == kernel]
        costs[0] += a
        costs[1] += b
    excess = [costs[k]+terminal[p][k]-reference[k] for k in range(2)]
    assert max(excess) == value and min(excess) >= 0 and value >= floor
    # A fully informed planner can use ANY prefix route, then a suffix
    # policy that ignores any extra requests beyond h. Each such pair
    # upper-bounds even the hardest continuation of a revealed prefix.
    full = None
    if close_gap:
        full = clairvoyant(layers, start, source, advance, worst, floor, word, value)
        assert offline(layers, terminal, start, full["word"])[0] == full["lower"]
        if full["lower"] == full["upper"] < value:
            full["extension"] = extension(layers, start, h, full["lower"], advance, worst)
    if emit is not None:
        emit(source, choices, worst, value)
    states = worst.cache_info().currsize
    worst.cache_clear()
    advance.cache_clear()
    return dict(value=value, frontier=points, states=states, peak=peak, witness=word,
                route=route, excess=excess, full_lower=floor, witness_width=width, clairvoyant=full)

def clairvoyant(layers, start, source, advance, worst, lower, word, upper, limit=120000):
    """Bound the hardest word when all requests, but not prices, are known."""
    witness, visits, leaves, skipped = tuple(word), 0, 0, lower
    n = len(layers)

    def visit(i, u, paths, prefix, bound):
        nonlocal lower, witness, visits, leaves, skipped
        if bound <= lower:
            return
        if i == n:
            # Suffix consists of the terminal cost only: this bound is exact.
            lower, witness = bound, prefix
            leaves += 1
            return
        if visits >= limit:
            skipped = max(skipped, bound)
            return
        visits += 1
        children = []
        for m in range(len(layers[i][0])):
            v, left, right = advance(i, u, m)
            candidates = {}
            for p, points in paths.items():
                for a, b, f, _ in layers[i][p][m]:
                    candidates.setdefault(f, []).extend((x+a-left, y+b-right) for x, y in points)
            next_paths = {f: frontier(raw) for f, raw in candidates.items()}
            child = min(price(worst(i+1, f, v, ()), paid)
                        for f, points in next_paths.items() for paid in points)
            # At the last token store the exact value. At other nodes
            # inherit the parent's upper bound if it is tighter.
            if i+1 == n:
                assert child <= bound
            children.append((min(bound, child), m, v, next_paths))
        for cost, m, v, new in sorted(children, reverse=True):
            visit(i+1, v, new, prefix+(m,), cost)
            if lower == upper:
                break

    visit(0, source, {start: ((0, 0),)}, (), upper)
    return dict(lower=lower, upper=max(lower, skipped), word=witness,
                expanded=visits, improved=leaves)


def extension(layers, start, baseline, target, advance, worst, limit=160000):
    """Test extra preview against the proven full-word floor.

    Use a smaller-preview policy to settle easy prefixes. For a failed
    test, retain a finite set of request sequences forcing the failure.
    """
    n = len(layers)
    source = ((0, 0), None) if start == 0 else (None, (0, 0))

    @lru_cache(maxsize=24000)
    def fallback(i, p, u, pending):
        if len(pending) <= baseline:
            return worst(i, p, u, pending)
        v, left, right = advance(i, u, pending[0])
        return frontier((x+a-left, y+b-right)
                        for a, b, f, _ in layers[i][p][pending[0]]
                        for x, y in fallback(i+1, f, v, pending[1:]))

    class BudgetExceeded(Exception):
        pass

    def fails(i, p, u, visible, paid):
        nonlocal visits
        visits += 1
        if visits > limit:
            raise BudgetExceeded
        if price(fallback(i, p, u, visible), paid) <= target:
            return set()
        if i == n:
            return {()}
        if len(visible) < min(n-i, delay+1):
            for m in range(len(layers[i][0])):
                conflict = fails(i, p, u, visible+(m,), paid)
                if conflict:
                    return conflict
            return set()
        v, left, right = advance(i, u, visible[0])
        proof = set()
        for a, b, f, _ in layers[i][p][visible[0]]:
            moved = paid[0]+a-left, paid[1]+b-right
            conflict = fails(i+1, f, v, visible[1:], moved)
            if not conflict:
                return set()
            proof.update((visible[0],)+tail for tail in conflict)
        return proof

    results = []
    for delay in range(baseline+1, n):
        visits = 0
        try:
            proof = fails(0, start, source, (), (0, 0))
        except BudgetExceeded:
            results.append(dict(delay=delay, visits=visits, status="open"))
            break
        results.append(dict(delay=delay, visits=visits, status="conflict" if proof else "met",
                            words=sorted(proof)))
        if not proof:
            break
    fallback.cache_clear()
    return results
