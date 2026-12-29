"""Compile activation bands into guards with a nonincreasing FP32 completion."""
from layout_guard import compile_guard
from layout_transfer import describe, make_game

# 0 = FP32, 1 = whole INT8, 2 = partial INT8, 3 = BF16.
# Four cells, ordered by increasing peak/RMS ratio.
MENUS = {
    "fp32": ((0,),) * 4,
    "binary": ((0, 1), (0,), (0,), (0,)),
    "binary75": ((0, 1), (0, 1), (0,), (0,)),
    "partial": ((0, 1, 2), (0, 2), (0,), (0,)),
    "graded": ((0, 1, 2, 3), (0, 2, 3), (0, 3), (0,)),
    "unrestricted": ((0, 1, 2, 3),) * 4,
}


def restrict(game, labels):
    layers, end, start = game
    return [[[tuple(row[m]) for m in labels] for row in table] for table in layers], end, start


def compare_alphabets(profile):
    game = make_game(profile)
    reports = {}
    for key, labels in (("binary", [0, 1]), ("partial", [0, 1, 2]),
                        ("bfloat", [0, 1, 3]), ("all", [0, 1, 2, 3])):
        reports[key] = describe(restrict(game, labels))
    for k in ("partial", "bfloat"):
        for field in (lambda r: max(r["peak"]), lambda r: r["greedy"]["greedy_gap_ns"]):
            assert field(reports["binary"]) <= field(reports[k]) <= field(reports["all"])
    return reports


def fallback(game):
    layers, end, _ = game
    tail = [end]
    for layer in reversed(layers):
        tail.append(tuple(min(c + tail[-1][f] for c, f, _ in row[0]) for row in layer))
    return tail[::-1]


def compile_bands(game):
    """Minimize the cost of returning to FP32 after this block within the guard."""
    layers, _, start = game
    guard, count = compile_guard(game)
    tail = fallback(game)

    def bind(menus):
        ids = {(0, start, 0): 0}
        queue = list(ids)
        rows = []
        for i, p, source in queue:
            row = []
            for permitted in menus:
                options = []
                for m in permitted:
                    if i == len(layers)-1 and m:
                        continue
                    entry = guard.rows[source][m]
                    if entry is None:
                        continue
                    k, dst = entry
                    (price, f), = [(v, q) for v, q, j in layers[i][p][m] if k == j]
                    options.append((price + tail[i+1][f], m, k, f, dst))
                value, m, k, f, dst = min(options)
                assert value <= tail[i][p]
                target = None
                if dst is not None:
                    key = (i+1, f, dst)
                    if key not in ids:
                        ids[key] = len(ids)
                        queue.append(key)
                    target = ids[key]
                row.append((k, target))
            rows.append((len(set(row)) > 1, row))
        return rows

    return {name: bind(menus) for name, menus in MENUS.items()}, count
