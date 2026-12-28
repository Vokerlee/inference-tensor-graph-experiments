"""Exact finite checks of order separation for a triangular PBQP bound.

Run without dependencies. The Schur complement below eliminates real
variables over rational coefficients and never uses rounded Cholesky
factors. Variable zero is the constant 1 in the quadratic form.
"""

from fractions import Fraction
from itertools import permutations, product


def quadratic(n, d, weight):
    m = 4*n*n
    a = 2*m+1
    matrix = [[0]*(n+1) for _ in range(n+1)]
    for i in range(1, n+1):
        matrix[i][i] = a*a if i == d else a
        for j in range(1, i):
            special = (j, i) == (1, 2)
            scale = a if special else a*weight
            matrix[i][i] += scale
            matrix[j][j] += scale
            matrix[i][j] = matrix[j][i] = scale if special else -scale
    matrix[d][0] = matrix[0][d] = -m*a
    return matrix


def prefix_forms(matrix):
    """Minimize over an unconstrained real suffix, one variable at a time."""
    forms = [matrix]
    while len(matrix) > 1:
        *cross, diagonal = matrix[-1]
        assert diagonal > 0
        matrix = [[matrix[i][j]-Fraction(u*v, diagonal) for j, v in enumerate(cross)]
                  for i, u in enumerate(cross)]
        forms.append(matrix)
    return forms[::-1]


def scaled(forms):
    """Clear denominators independently at each level."""
    from math import lcm

    result = []
    for form in forms:
        factor = lcm(*(x.denominator for row in form for x in row))
        result.append((factor, [[int(x*factor) for x in row] for row in form]))
    return result


def value(form, selected):
    return sum(form[i][j] for i in selected for j in selected)


def solve(forms, incumbent):
    expanded = 0

    def visit(size, selected):
        nonlocal expanded, incumbent
        scale, matrix = forms[size]
        bound = value(matrix, selected)
        if bound >= incumbent*scale:
            return
        if size == len(forms)-1:
            assert scale == 1
            incumbent = bound
            return
        expanded += 1
        visit(size+1, selected)
        visit(size+1, selected+(size+1,))

    visit(0, (0,))
    assert incumbent == 0
    return expanded


def check(n, weight):
    """At weight two only the simultaneous n-site replacement improves."""
    a = 8*n*n+1
    local = a*(n+4)
    words = []
    for bits in product(range(2), repeat=n):
        k = sum(bits)
        crossing = (bits[0]-bits[1])**2
        cost = a*(k+weight*(k*(n-k)-crossing)+(bits[0]+bits[1])**2)
        words.append((tuple([0]+[i+1 for i, x in enumerate(bits) if x]), cost))
    radius = n if weight == 2 else n-1
    assert min(n+1-len(x) for x, c in words if c < local) == radius
    assert all(c > local for x, c in words if n+1-radius < len(x) <= n)
    assert sum(c == 0 for x, c in words) == 1
    for d in range(1, n+1):
        matrix = quadratic(n, d, weight)
        assert all(value(matrix, x) == c for x, c in words)
        forms = scaled(prefix_forms(matrix))
        known, unknown = solve(forms, 0), solve(forms, local)
        assert known == work(n, d, False)
        assert unknown == work(n, d, True)
        print(f"n={n} radius={radius} d={d} prefixes from zero={known} from local={unknown}")
    return local


def work(n, position, local):
    """Expansions to completion in a zero-first depth-first traversal."""
    return 2**position-1+(n-position if local else 0)


def position(n, slots):
    """Earliest position per vertex in a balanced set of fixed orders."""
    orders = [list(range(first, n, slots)) for first in range(min(n, slots))]
    for order in orders:
        order.extend(i for i in range(n) if i not in order)
    return [min(order.index(d)+1 for order in orders) for d in range(n)]


def race(n, local):
    # For two slots the first order can be fixed up to relabeling.
    # Measure all ranks from rational suffix solves before combining them.
    ranks = list(range(n))
    costs = []
    for order in (ranks, ranks[::-1], ranks[::2]+ranks[1::2]):
        trials = []
        for vertex in ranks:
            original = quadratic(n, vertex+1, 2)
            indices = [0]+[v+1 for v in order]
            form = [[original[i][j] for j in indices] for i in indices]
            trials.append(solve(scaled(prefix_forms(form)), local))
            assert trials[-1] == work(n, order.index(vertex)+1, True)
        if not costs:
            costs = trials
    target = [costs[i//2] for i in ranks]
    best_worst = best_sum = None
    for other in permutations(costs):
        values = [min(a, b) for a, b in zip(costs, other, strict=True)]
        if best_worst is None or max(values) < best_worst:
            best_worst = max(values)
        if best_sum is None or sum(values) < best_sum:
            best_sum = sum(values)
    assert best_worst == max(target) and best_sum == sum(target)
    print(f"all two-slot races n={n}: worst={best_worst} sum={best_sum}")


def portfolios(n):
    for workers in (1, 2, 3, 4):
        for bits in range(5):
            slots = workers*2**bits
            actual = position(n, slots)
            assert actual == [1+k//slots for k in range(n)]
            effort = [work(n, k, True) for k in actual]
            print(f"n={n} workers={workers} bits={bits} worst={max(effort)} "
                  f"randomized={Fraction(sum(effort), n)}")


if __name__ == "__main__":
    for n in range(7, 13):
        check(n, 1)
        seed = check(n, 2)
        portfolios(n)
        if n <= 9:
            race(n, seed)
