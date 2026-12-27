"""Integer encoders of probability rows and an optional shared column sum."""

from itertools import accumulate


def round_total(weights, cap, limit, *, fixed=None):
    """Select a legal total by the peak, then distribute residual units."""
    n = len(weights)
    mass = sum(weights)
    assert mass > 0 and min(weights) >= 0
    if fixed is not None:
        total = fixed
    elif limit <= cap:
        total = limit
    else:
        peak = max(weights)
        extra = max(
            d for d in range(min(n // 2, limit - cap) + 1)
            if n * (cap + d) * peak <= (n * cap + d) * mass
        )
        total = cap + extra

    quotients = [divmod(total * w, mass) for w in weights]
    row = [min(cap, q) for q, _ in quotients]
    remaining = total - sum(row)
    order = sorted(range(n), key=lambda i: -quotients[i][1])
    while remaining:
        previous = remaining
        for i in order:
            if row[i] < cap and remaining:
                row[i] += 1
                remaining -= 1
        assert previous > remaining
    return row


def projected_grid(weights, cap):
    """Minimize the centered squared distance by sorted prefix updates."""
    n, mass = len(weights), sum(weights)
    pairs = [divmod(cap * x, mass) for x in weights]
    row = [q for q, _ in pairs]
    order = sorted(range(n), key=lambda i: -pairs[i][1])
    residual_sum = sum(r for _, r in pairs)
    square_sum = sum(r * r for _, r in pairs)
    best = (n * square_sum - residual_sum**2, 0)
    for k, i in enumerate(order[:-1], 1):
        square_sum += mass * (mass - 2 * pairs[i][1])
        residual_sum -= mass
        best = min(best, (n * square_sum - residual_sum**2, k))
    for i in order[:best[1]]:
        row[i] += 1
    assert min(row) >= 0 and max(row) <= cap
    return row


def two_choices(weights, cap):
    """Select on two group counts and two integer residue sums only."""
    n, mass = len(weights), sum(weights)
    floors, high = [], []
    counts, residuals = [0, 0], [0, 0]
    for weight in weights:
        q, r = divmod(cap * weight, mass)
        group, local = divmod(2 * r, mass)
        floors.append(q)
        high.append(group)
        counts[group] += 1
        residuals[group] += local

    def endpoint_bound(low):
        upper = 1 - low
        mean = sum(residuals) + mass * counts[upper]
        if mean <= n * mass:
            return (mass * counts[low] - residuals[low]) * mean
        return residuals[upper] * (2 * n * mass - mean)

    choice = int(endpoint_bound(1) < endpoint_bound(0))
    return [q + choice * flag for q, flag in zip(floors, high, strict=True)], choice


def corrected_numerator(codes, column, cap):
    """Return the exact pre-division result and all intermediate magnitudes."""
    products = (c * v for c, v in zip(codes, column, strict=True))
    partial = list(accumulate(products))
    shared = list(accumulate(column))
    n = len(codes)
    coefficient = cap - sum(codes)
    result = n * partial[-1] + coefficient * shared[-1]
    bounds = (
        max(map(abs, partial)),
        max(map(abs, shared)),
        abs(coefficient),
        abs(result),
    )
    return result, bounds
