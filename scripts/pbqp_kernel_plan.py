"""Exact resource-constrained search on a chain of grouped residual blocks."""

from itertools import product

# Physical storage of the two convolution and three matrix implementations.
FORMATS = (0, 1, 0, 1, 1)
NAMES = ("conv_nchw", "conv_nhwc", "addmm_nchw", "linear_nhwc", "dynamic_int8")
OPTIONS = tuple(product(range(5), range(2), range(5)))


def mode(option):
    expand, _, project = option
    return 2 * (expand == 4) + (project == 4)


def price(row, previous, option, treatment="shared"):
    """Cost a single block in ns. Previous and output formats determine the skip."""
    e, d, p = option
    first, last = FORMATS[e], FORMATS[p]
    cost = row["expand"][e] + row["depthwise"][d] + row["project"][p]
    if row["skip"]:
        cost += row["add"][last]
    if treatment == "independent":
        return cost
    copies = int(previous != first)
    if row["skip"] and previous != last and (treatment == "duplicate" or first == previous):
        copies += 1
    return (cost + copies * row["entry"][previous]
            + (first != d) * row["wide"][first] + (d != last) * row["thin"][d])


def optimize(rows, final, cap, treatment="shared", *, fixed=None):
    """Keep the least cost at each (output storage, spent error units)."""
    def transitions(i, row):
        options = OPTIONS
        if fixed is not None:
            options = [opt for opt in options if mode(opt) == fixed[i]]
        if treatment == "nhwc":
            options = [opt for opt in options if FORMATS[opt[0]] == opt[1] == FORMATS[opt[2]] == 1]
        return {prev: [(o, FORMATS[o[2]], row["units"][mode(o)], price(row, prev, o, treatment))
                              for o in options] for prev in (0, 1)}

    tables = [transitions(i, row) for i, row in enumerate(rows)]
    return chain(tables, 1, (0 if treatment == "independent" else final, 0), cap)


def chain(tables, start, exit_costs, cap):
    """Eliminate successive groups, keeping one optimum per separator and resource total."""
    frontier = {(start, 0): (0, ())}
    for transitions in tables:
        after = {}
        for (prev, used), (total, path) in frontier.items():
            for opt, last, error, latency in transitions[prev]:
                if used + error > cap:
                    continue
                key = (last, used + error)
                candidate = (total + latency, path + (opt,))
                if key not in after or candidate < after[key]:
                    after[key] = candidate
        frontier = after
    return min((total + exit_costs[last], path)
               for (last, _), (total, path) in frontier.items())


def total_cost(rows, final, path, treatment="shared"):
    prev, cost = 1, 0
    for row, option in zip(rows, path, strict=True):
        cost += price(row, prev, option, treatment)
        prev = FORMATS[option[2]]
    return cost + (final if prev == 0 and treatment != "independent" else 0)


def units(rows, path):
    return sum(row["units"][mode(opt)] for row, opt in zip(rows, path, strict=True))


def plans(rows, final):
    # Check every two-block plan for one neighboring pair with a skip.
    i = next(i for i, row in enumerate(rows[1:]) if row["skip"])
    pair = rows[i:i+2]
    budget = max(row["units"][3] for row in pair)
    for rule in ("shared", "duplicate", "independent"):
        best = min((total_cost(pair, final, path, rule), path)
                   for path in product(OPTIONS, repeat=2) if units(pair, path) <= budget)
        assert optimize(pair, final, budget, rule) == best
    result = {"cf": ((0, 0, 0),)*len(rows), "cl": ((1, 1, 1),)*len(rows),
              "gemm_cf": ((2, 0, 2),)*len(rows), "gemm_cl": ((3, 1, 3),)*len(rows),
              "quant": ((4, 1, 4),)*len(rows)}
    # 0, 1/4, 1/2 and the full cost of quantizing both pointwise layers.
    full = units(rows, result["quant"])
    for percent in (0, 25, 50, 100):
        cap = full * percent // 100
        for rule in ("shared", "independent", "duplicate", "nhwc"):
            value, path = optimize(rows, final, cap, rule)
            assert total_cost(rows, final, path, rule) == value and units(rows, path) <= cap
            result[f"{rule}_{percent}"] = path
        baseline = result[f"nhwc_{percent}"]
        _, fixed = optimize(rows, final, cap, fixed=[mode(o) for o in baseline])
        result[f"separate_{percent}"] = fixed
        assert units(rows, fixed) <= cap
        joint = result[f"shared_{percent}"]
        for competitor in ("separate", "independent", "duplicate", "nhwc"):
            assert total_cost(rows, final, joint) <= total_cost(rows, final, result[f"{competitor}_{percent}"])
    return result
