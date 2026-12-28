"""Verify the nine-label residual family using exact Schur complements."""

from itertools import product

from pbqp_separation import prefix_forms, scaled, value


CUBE = list(product((-1, 1), repeat=3))
FIELD = [x*y for x, y, z in CUBE]
OTHER = [y*z for x, y, z in CUBE]
SWAP = [CUBE.index((z, y, x)) for x, y, z in CUBE]


def dot(u, v):
    return sum(a*b for a, b in zip(u, v, strict=True))


def matrix(n, distinguished):
    """Clear denominators by 64 n^3. Coordinate zero is the constant 1."""
    scale = 64*n**3
    stiff = scale*8*n
    form = [[0]*(8*n+1) for _ in range(8*n+1)]
    for i in range(n):
        axis = FIELD if i == distinguished else OTHER
        for a, vector in enumerate(CUBE):
            row = 1+8*i+a
            form[0][row] = form[row][0] = scale*FIELD[a]
            for j in range(n):
                for b, other in enumerate(CUBE):
                    pair = stiff*(n-1 if i == j else -1)*dot(vector, other)
                    if i == j:
                        pair += stiff*(a == b)+(1-stiff//8)*axis[a]*axis[b]
                    form[row][1+8*j+b] = pair
    return form


def inspect_blocks(form, n, distinguished):
    """Compare every labeled length, pair and local Gram up to a permutation."""
    start = 1+8*distinguished
    scores = []
    for i in range(n):
        offset = 1+8*i
        perm = range(8) if i == distinguished else SWAP
        for a, x in enumerate(perm):
            assert form[offset+a][offset+a] == form[start+a][start+a]
            assert form[0][offset+a] == form[0][start+a]
            for b, y in enumerate(perm):
                assert form[offset+a][offset+b] == form[start+x][start+y]
        curvature = sum(FIELD[a]*FIELD[b]*form[offset+a][offset+b]
                        for a, b in product(range(8), repeat=2))
        assert curvature == (64 if i == distinguished else 4096*n**4)
        scores.append(curvature)
    assert scores.index(min(scores)) == distinguished
    return [[entry if i == 0 or j == 0 or i == j or (i-1)//8 != (j-1)//8 else 0
             for j, entry in enumerate(row)] for i, row in enumerate(form)]


def check_leaves(form, n):
    """All assignment values, including all nine uniform local minima."""
    constant = [value(form, (0,)+tuple(1+8*i+a for i in range(n)))
                for a in range(8)]
    assert min(constant) > 0
    varying = 0
    for labels in product(range(9), repeat=n):
        if len(set(labels)) == 1:
            continue
        selected = (0,)+tuple(8*i+a for i, a in enumerate(labels) if a)
        assert value(form, selected) > max(constant)
        varying += 1
    assert varying == 9**n-9
    return min(constant)


def count(forms, incumbent):
    def visit(depth, selected):
        nonlocal incumbent
        scale, form = forms[depth]
        bound = value(form, selected)
        if bound >= incumbent*scale:
            return 0
        if depth == len(forms)-1:
            assert scale == 1
            incumbent = bound
            return 0
        expanded = 1+visit(depth+1, selected)
        for label in range(1, 9):
            expanded += visit(depth+1, selected+(8*depth+label,))
        return expanded

    expanded = visit(0, (0,))
    assert incumbent == 0
    return expanded


def check(n):
    common = None
    counts = []
    for d in range(n):
        form = matrix(n, d)
        discrete = inspect_blocks(form, n, d)
        if common is None:
            common = discrete
            local = check_leaves(form, n)
        assert discrete == common
        # Eliminate every real coordinate. Test only complete vertex blocks.
        forms = scaled(prefix_forms(form)[::8])
        observed = count(forms, local)
        assert observed == count(forms, 0)
        assert observed == (9**(d+1)-1)//8+n-d-1
        counts.append(observed)
    print("cube", n, "proper prefixes for each distinguished position", counts)


if __name__ == "__main__":
    for size in range(2, 6):
        check(size)
