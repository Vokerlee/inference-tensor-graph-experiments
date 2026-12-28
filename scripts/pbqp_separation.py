"""Exact finite checks of order separation for a triangular PBQP bound.

Run without dependencies. The Schur complement below eliminates real
variables over rational coefficients and never uses rounded Cholesky
factors. Variable zero is the constant 1 in the quadratic form.
"""

from fractions import Fraction
from itertools import product


def quadratic(n, d):
    m = 4*n*n
    a = 2*m+1
    matrix = [[0]*(n+1) for _ in range(n+1)]
    for i in range(1, n+1):
        matrix[i][i] = a*a if i == d else a
        for j in range(1, i):
            matrix[i][i] += a
            matrix[j][j] += a
            matrix[i][j] = matrix[j][i] = a if (j, i) == (1, 2) else -a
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


def check(n):
    a = 8*n*n+1
    local = a*(n+4)
    words = []
    for bits in product(range(2), repeat=n):
        k = sum(bits)
        cost = a*(k*(n+1-k)+4*bits[0]*bits[1])
        words.append((tuple([0]+[i+1 for i, x in enumerate(bits) if x]), cost))
    assert min(n+1-len(x) for x, c in words if c < local) == n-1
    assert all(c > local for x, c in words if 2 < len(x) <= n)
    assert sum(c == 0 for x, c in words) == 1
    for d in range(1, n+1):
        matrix = quadratic(n, d)
        assert all(value(matrix, x) == c for x, c in words)
        if d in (1, n):
            forms = scaled(prefix_forms(matrix))
            known, unknown = solve(forms, 0), solve(forms, local)
            assert known == (1 if d == 1 else 2**n-1)
            assert unknown == (n if d == 1 else 2**n-1)
            print(f"n={n} d={d} prefixes from zero={known} from local={unknown}")


if __name__ == "__main__":
    for n in range(7, 13):
        check(n)
