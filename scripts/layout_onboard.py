"""Prepare two fresh execution profiles and a price-only greedy control."""
from time import perf_counter_ns

from layout_cheapest import minimum
from layout_deploy import bind, fixed_program
from layout_lookahead import transitions
from layout_portable import common, greatest
from layout_price_guard import Prices
from layout_protect import protect
from layout_reactive import robust


def immediate(game, approved):
    """Compile the cheapest current transition. Do not query future approvals."""
    layers, end, start = game
    queue = [(0, start)]
    index = {queue[0]: 0}
    out = bytearray()
    for i, p in queue:
        last = i == len(layers)-1
        for m in (0, 0 if last else approved):
            _, dest, kernel = min((c+(end[f] if last else 0), f, k)
                                  for c, f, k in layers[i][p][m])
            target = 255
            if not last:
                key = i+1, dest
                if key not in index:
                    index[key] = len(queue)
                    queue.append(key)
                target = index[key]
            out.extend((m, kernel, target))
    return bytes(out)


def prepare(prices):
    start = perf_counter_ns()
    games = [transitions("axis", p["rows"], p["final_ns"])[:3] for p in prices]
    convert = perf_counter_ns()
    tables = [greatest(g)[0] for g in games]
    menus = common(tables)
    compiled = perf_counter_ns()
    allowed = (0, 7)
    local = [Prices(g, t, (0,)*12) for g, t in zip(games, tables, strict=True)]
    optimum = minimum(local, menus, allowed, 12)
    # First obtain the unconstrained optimum, then apply the same external
    # last-block veto for both sides. Do not re-optimize the fixed schedule.
    plan = optimum["plan"][:-1]+(0,)
    blobs = [{"fixed": bind(t, fixed_program(plan))} for t in tables]
    fixed = perf_counter_ns()
    feedback, work = robust(games, menus, plan, allowed)
    for t, bundle in zip(tables, blobs, strict=True):
        bundle["feedback"] = protect(bind(t, feedback), plan, [12])
    end = perf_counter_ns()
    for g, bundle in zip(games, blobs, strict=True):
        bundle["greedy7"] = immediate(g, 7)
        bundle["greedy6"] = immediate(g, 6)
    timers = dict(convert=convert-start, menus=compiled-convert, fixed=fixed-compiled,
                  feedback=end-fixed, greedy=perf_counter_ns()-end)
    return games, blobs, dict(optimum=optimum, plan=plan, states=work), timers
