"""Exact coefficient test for a local four-output 3x3 convolution."""

from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path

CHANNELS = 128
PEAK = 8
DIVISOR = 120
A, B, C = range(3)
ZERO, INF = (1, 0), (0, 1)
ONE, NEG_ONE = (1, 1), (1, -1)
TWO, NEG_TWO = (1, 2), (1, -2)
HALF, NEG_HALF = (2, 1), (2, -1)
GRIDS = (
    (ZERO, INF, ONE, NEG_ONE, NEG_TWO, HALF),
    (ZERO, INF, ONE, NEG_ONE, TWO, NEG_HALF),
    (ZERO, INF, TWO, NEG_TWO, HALF, NEG_HALF),
)
Point = tuple[int, int]


def monomials(point: Point, degree: int):
    z, t = point
    return tuple(z ** (degree - j) * t ** j for j in range(degree + 1))


def form(row: int, point: Point):
    """Multiply the five remaining factors as homogeneous polynomials."""
    assert point in GRIDS[row]
    values = [1]
    for root in GRIDS[row]:
        if root == point:
            continue
        z, t = root
        a, b = (1, 0) if root == INF else (-t, z)
        values = [a * x + b * y for x, y in zip([*values, 0], [0, *values])]
    assert len(values) == 6
    return tuple(values)


@dataclass(frozen=True)
class Panel:
    row: int
    activation: tuple[int, ...]
    weight: tuple[int, ...]


@dataclass(frozen=True)
class Issue:
    point: Point
    multiplier: int
    panels: tuple[Panel, Panel]


def panel(row: int, point: Point, gain=1):
    """The squared gain is applied as one factor on each operand."""
    return Panel(row, tuple(gain * x for x in form(row, point)),
                 tuple(gain * w for w in monomials(point, 2)))


def endpoints(point: Point):
    weights = monomials(point, 2)
    shift = int(point == INF)
    x = [0] * 6
    x[shift], x[shift + 2], x[shift + 4] = 1, -4, 1
    y = [0] * 6
    y[shift + 2] = -1
    return (
        Issue(point, 60, (panel(A, point), panel(B, point))),
        Issue(point, 30, (Panel(C, tuple(x), tuple(4 * w for w in weights)),
                          Panel(C, tuple(y), weights))),
    )


def signed_one(point: Point, first: int, second: int):
    part = panel(second, point)
    negative = Panel(second, tuple(-x for x in part.activation), part.weight)
    return Issue(point, 20, (panel(first, point), negative))


def program():
    return (
        *endpoints(ZERO),
        *endpoints(INF),
        signed_one(ONE, A, B),
        signed_one(NEG_ONE, B, A),
        Issue(NEG_TWO, 1, (panel(A, NEG_TWO, 2), panel(C, NEG_TWO))),
        Issue(TWO, 1, (panel(B, TWO, 2), panel(C, TWO))),
        Issue(HALF, -1, (panel(A, HALF, 2), panel(C, HALF))),
        Issue(NEG_HALF, -1, (panel(B, NEG_HALF, 2), panel(C, NEG_HALF))),
    )


def coefficient_errors(issues):
    """Compare every bilinear coefficient, even across different tap rows."""
    errors = 0
    for xr, x, wr, w, site in product(range(3), range(6), range(3), range(3), range(4)):
        expected = DIVISOR if xr == wr and x == site + w else 0
        actual = sum(
            i.multiplier * monomials(i.point, 3)[site]
            * p.activation[x] * p.weight[w]
            for i in issues for p in i.panels if xr == wr == p.row
        )
        errors += actual != expected
    return errors


def operand_bound(v):
    return PEAK * sum(map(abs, v))


def audit():
    issues = program()
    assert len(issues) == 10 and all(len(i.panels) == 2 for i in issues)
    errors = coefficient_errors(issues)
    assert errors == 0
    # Delete one of the two products representing 4 - 17 t^2 + 4 t^4.
    corrupt = list(issues)
    pair = corrupt[1].panels
    missing = Panel(C, (0,) * 6, pair[1].weight)
    corrupt[1] = Issue(ZERO, 30, (pair[0], missing))
    control = coefficient_errors(corrupt)
    assert control == 1

    stages, totals = [], [0] * 4
    for i in issues:
        act = [operand_bound(p.activation) for p in i.panels]
        wt = [operand_bound(p.weight) for p in i.panels]
        assert max(act + wt) <= 127
        bound = CHANNELS * sum(a * b for a, b in zip(act, wt))
        for site, m in enumerate(monomials(i.point, 3)):
            totals[site] += bound * abs(i.multiplier * m)
        stages.append(dict(point=i.point, multiplier=i.multiplier,
                           rows=[p.row for p in i.panels], activations=act,
                           weights=wt, partial_sum_bound=bound))
    assert max(totals) < 2 ** 31
    # The direct endpoint form fails even in the smaller peak-six cube.
    peak_six = 6 * sum(map(abs, form(C, ZERO)))
    assert peak_six == 150
    return dict(activation_and_weight_peak=PEAK, channels=CHANNELS,
                issues=len(issues), slots_per_issue=2 * CHANNELS, divisor=DIVISOR,
                tests=3 * 6 * 3 * 3 * 4, errors=errors,
                omitted_product_errors=control, unsplit_endpoint_peak=peak_six,
                numerator_bounds=totals, stages=stages)


if __name__ == "__main__":
    result = audit()
    Path("local-strip.json").write_text(json.dumps(result, indent=2) + "\n")
    print({k: v for k, v in result.items() if k != "stages"})
