"""Compile short temporal filters to sums with one output direction each."""

from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from math import gcd, lcm

DIRECTIONS = ((-1, 1), (0, 1), (1, 1))


def reduce_rows(rows):
    """Return a rational reduced echelon system and its pivot columns."""
    rows = [list(map(Fraction, row)) for row in rows]
    pivots = []
    for col in range(len(rows[0])):
        pos = len(pivots)
        candidate = next((i for i in range(pos, len(rows)) if rows[i][col]), None)
        if candidate is None:
            continue
        rows[pos], rows[candidate] = rows[candidate], rows[pos]
        rows[pos] = [x / rows[pos][col] for x in rows[pos]]
        for i, row in enumerate(rows):
            if i != pos and row[col]:
                rows[i] = [x - row[col] * y for x, y in zip(row, rows[pos])]
        pivots.append(col)
    return rows, pivots


def null_vectors(rows):
    echelon, pivots = reduce_rows(rows)
    for col in sorted(set(range(len(rows[0]))) - set(pivots)):
        vector = [0] * len(rows[0])
        vector[col] = 1
        for pivot, row in zip(pivots, echelon):
            vector[pivot] = -row[col]
        yield vector


def primitive(values):
    scale = lcm(*(x.denominator for x in values))
    integers = [int(x * scale) for x in values]
    divisor = gcd(*integers)
    return tuple(x // divisor for x in integers)


def unit(size, i):
    return [int(i == j) for j in range(size)]


def forms(size):
    """Generate an integral basis of the allowed weight forms at each slope."""
    assert size in (2, 3)
    length = 3 * size
    axis = [unit(length, i) for i in range(length)]
    shift = [[0] * length for _ in range(size)] + axis[:2 * size]
    if size == 2:
        extra = (0, 1, (2, 5))
    else:
        shift[0][0], shift[1][1] = 1, -1
        extra = (2, 3, (5, 7))

    first, second, (left, right) = extra
    for slope, _ in DIRECTIONS:
        rows = [[x - slope * y for x, y in zip(row, e)]
                for row, e in zip(shift, axis)]
        excluded = {first, second, left, right}
        restrictions = [row for i, row in enumerate(rows) if i not in excluded]
        restrictions.append([x - y for x, y in zip(rows[left], rows[right])])
        for vector in null_vectors(restrictions):
            yield (slope, 1), primitive(vector)


@dataclass(frozen=True)
class Product:
    direction: tuple[int, int]
    weights: tuple[int, ...]
    inputs: tuple[Fraction, ...]


def synthesize(columns, targets):
    """Solve for each product's input form from the desired coefficient tensor."""
    matrix = [[s * w for s in direction for w in weights]
              for direction, weights in columns]
    system = [list(row) + list(target) for row, target in zip(zip(*matrix), targets)]
    rows, pivots = reduce_rows(system)
    if pivots != list(range(len(columns))):
        raise ValueError("Coefficient identity has no unique program")
    return tuple(Product(direction, weights, tuple(row[len(columns):]))
                 for (direction, weights), row in zip(columns, rows))


def target(size):
    # Input order: the four actual planes, then the foreign early term per channel.
    return [unit(5 * size, output * size + tap) for output in (0, 1)
            for tap in range(3 * size)]


@cache
def template(kind):
    if kind == "singleton":
        columns = [((c, 1), (c * c, c, 1)) for c in (-1, 0, 1)]
        # Repeat the fourth direction's product on two existing issues.
        full = synthesize(columns + [((1, 0), (1, 0, 0))], target(1))
        last = full[-1]
        return full[:-1] + (Product((1, 1), last.weights, last.inputs),
                            Product((0, 1), last.weights, tuple(-x for x in last.inputs)))

    size = 2 if kind == "pair" else 3
    rows = target(size)
    for i in range(size):
        if size == 3 and i < 2:
            rows[i] = [(1 if i == 0 else -1) * x for x in unit(5 * size, size + i)]
        else:
            rows[i][4 * size + i] = -1
    return synthesize(list(forms(size)), rows)


@cache
def four_points(points):
    columns = [((1, z), (1, z, z * z)) for z in points]
    return synthesize(columns, target(1))


def issue_count(channels, width):
    return max(-(-4 * channels // width), 1 - (-3 * channels // width))


def movable(channels, width, replies):
    count = issue_count(channels, width)
    gap = 3 * channels - (count - 2) * width
    if count == 3:
        return replies * gap <= channels
    return count == 4 and max(3, 2 * replies) * gap <= channels


def one_tap(tap, channel):
    return {(tap, channel): 1}


def lower(products, group, reply, early):
    """Expand one template with every wrong-reply operand still explicit."""
    size = len(group)
    for product in products:
        weights = {(i // size, group[i % size]): coefficient
                   for i, coefficient in enumerate(product.weights) if coefficient}
        inputs = {}
        for i, coefficient in enumerate(product.inputs):
            if not coefficient:
                continue
            plane, channel = divmod(i, size)
            channel = group[channel]
            if plane < 4:
                inputs[reply, plane, channel] = coefficient
            elif channel in early:
                source, sign = early[channel]
                assert source != reply
                inputs[source, 0, channel] = coefficient
                inputs[source, 1, channel] = -sign * coefficient
        yield product.direction, weights, inputs


def ordinary(channels, width):
    count = issue_count(channels, width)
    if count == 2:
        for i in range(channels):
            for j in range(3):
                yield (1, 0), one_tap(j, i), {(0, j, i): 1}
                yield (0, 1), one_tap(j, i), {(0, j + 1, i): 1}
    elif count == 3:
        for i in range(0, channels - 1, 2):
            yield from lower(template("pair"), (i, i + 1), 0, {})
        if channels % 2:
            yield from lower(template("singleton"), (channels - 1,), 0, {})
    else:
        for i in range(channels):
            points = tuple((4 * i + j) % count for j in range(4))
            yield from lower(four_points(points), (i,), 0, {})


def early_terms(channels, width, replies, *, native=False):
    """Emit the common prefix and return the assigned reply per source."""
    if not movable(channels, width, replies):
        raise ValueError("No move at the ordinary issue count")
    count = issue_count(channels, width)
    gap = 3 * channels - (count - 2) * width
    terms, assignment = [], {}
    for reply in range(replies):
        for j in range(gap):
            if count == 3:
                i = len(assignment)
                assignment[i] = reply, 0
                inputs = {(reply, 1, i): 1}
                if native:
                    terms.extend(((1, 1), one_tap(tap, i), inputs) for tap in (0, 1))
                else:
                    terms.append(((1, 1), {(0, i): 1, (1, i): 1}, inputs))
            else:
                for sign in (1, -1):
                    i = len(assignment)
                    assignment[i] = reply, sign
                    terms.append(((1, 0), one_tap(0, i),
                                  {(reply, 0, i): 1, (reply, 1, i): -sign}))
    return terms, assignment


def late_terms(channels, width, reply, assignment):
    if issue_count(channels, width) == 3:
        for i in range(channels):
            source, _ = assignment.get(i, (None, None))
            for offset, direction in enumerate(((1, 0), (0, 1))):
                for tap in range(3):
                    if source == reply and tap + offset == 1:
                        continue
                    inputs = {(reply, tap + offset, i): 1}
                    if source is not None and tap < 2:
                        inputs[source, 1, i] = -1
                    yield direction, one_tap(tap, i), inputs
        return

    active = [i for i in assignment if assignment[i][0] == reply]
    others = [i for i in range(channels) if assignment.get(i, (None,))[0] != reply]
    neutral = iter(others)
    for i in range(0, len(active), 2):
        group = active[i], active[i + 1], next(neutral)
        yield from lower(template("triple"), group, reply, assignment)
    for i in neutral:
        yield from lower(template("pair"), (i, next(neutral)), reply, assignment)
