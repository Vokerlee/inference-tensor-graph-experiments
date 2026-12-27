"""Pairwise costs for the four resolution groups, independent of the runtime."""

import itertools

import numpy as np


GROUPS = (range(9), range(9, 18), range(18, 27), range(27, 30))
SCALE = 10**12


def domains():
    return [list(itertools.combinations(group, len(group) // 3)) for group in GROUPS]


def unpack(choices, options):
    return [i for group, a in zip(options, choices, strict=True) for i in group[a]]


def fold(gram, options):
    """Expand ||reference + sum of site perturbations||^2 by resolution."""
    vectors = []
    unary = []
    pairs = {}
    for i, group in enumerate(options):
        v = np.zeros((len(group), 31))
        for j, sites in enumerate(group):
            v[j, np.asarray(sites) + 1] = 1
        unary.append(((v @ gram) * v).sum(axis=1) + 2 * v @ gram[:, 0])
        for h, earlier in enumerate(vectors):
            pairs[h, i] = 2 * earlier @ gram @ v.T
        vectors.append(v)
    return unary, pairs


def nearest(t):
    return np.rint(SCALE * t).astype(np.int64)


def exhaustive(u, w):
    """Use one 84-by-84 slab at a time, enumerate every feasible plan."""
    best = None
    for d, a in itertools.product(range(len(u[3])), range(len(u[0]))):
        b = u[1] + w[0, 1][a] + w[1, 3][:, d]
        c = u[2] + w[0, 2][a] + w[2, 3][:, d]
        slab = b[:, None] + c[None, :] + w[1, 2] + (u[3][d] + u[0][a] + w[0, 3][a, d])
        i, j = np.unravel_index(slab.argmin(), slab.shape)
        item = slab[i, j].item(), (a, int(i), int(j), d)
        if best is None or item < best:
            best = item
    return best


def descent(u, w):
    plan = [int(x.argmin()) for x in u]
    while True:
        old = plan.copy()
        for i, term in enumerate(u):
            scores = term.copy()
            for j, p in enumerate(plan):
                if i < j:
                    scores += w[i, j][:, p]
                if j < i:
                    scores += w[j, i][p]
            if scores.min() < scores[plan[i]]:
                plan[i] = int(scores.argmin())
        if plan == old:
            return plan


def plans(record):
    gram = np.asarray(record["gram"])
    assert gram.shape == (31, 31) and np.allclose(gram, gram.T, atol=1e-15, rtol=0)
    options = domains()
    u, w = fold(gram, options)
    real, x = exhaustive(u, w)
    integer, ix = exhaustive(list(map(nearest, u)), {k: nearest(t) for k, t in w.items()})
    assert x == ix and abs(integer/SCALE - real) <= 5.01 / SCALE
    diagonal = np.diag(gram)[1:] + 2 * gram[0, 1:]
    chosen = {
        "site": [a for g in GROUPS for a in sorted(g, key=diagonal.__getitem__)[:len(g)//3]],
        "group": unpack([v.argmin() for v in u], options),
        "descent": unpack(descent(u, w), options),
        "exact": unpack(x, options),
    }
    for key in ("independent", "joint", "direct"):
        chosen["block_" + key] = [3*i+j for i, j in enumerate(record["scores"][key]["plan"])]
    return chosen, gram, dict(choices=x, cost=integer, scale=SCALE, float_cost=real)
