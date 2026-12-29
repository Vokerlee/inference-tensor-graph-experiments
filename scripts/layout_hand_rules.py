"""What if the runtime uses a hand-written rule with local kernel prices?"""
from itertools import product

from layout_deploy import bind, fixed_program
from layout_insertions import compile_insertions
from layout_lookahead import evaluate, offline
from layout_onboard import immediate
from layout_portable import greatest
from layout_tail_check import cohort, execute, incumbent


def manual(game, mode):
    """Use only the current kernel price, block number and block 6 decision."""
    if mode not in ("fixed", "always", "conditional"):
        raise ValueError(mode)
    layers, end, start = game
    if len(layers) != 12:
        raise ValueError("the hand-written comparison uses 12 blocks")
    queue = [(1, start, False)]
    index = {queue[0]: 0}
    out = bytearray()
    for i, layout, six in queue:
        offer = i in (1, 6) or i == 7 and (mode == "always" or mode == "conditional" and six)
        for mask in (0, 7 if offer else 0):
            _, nxt, k = min((v+(end[f] if i == 12 else 0), f, j)
                            for v, f, j in layers[i-1][layout][mask])
            target = 255
            if i < 12:
                key = i+1, nxt, i == 6 and mask == 7
                if key not in index:
                    index[key] = len(queue)
                    queue.append(key)
                target = index[key]
            out.extend((mask, k, target))
    return bytes(out)


def programs():
    games = list(cohort().values())
    plan = incumbent()
    tables = [greatest(g)[0] for g in games]
    report, blobs = compile_insertions(games, plan, 7, 1, [12], tables=tables)
    assert report["changed"] == 1024
    for g, t, blob in zip(games, tables, blobs, strict=True):
        yield g, dict(fixed=bind(t, fixed_program(plan)), once=blob,
                      simple=manual(g, "fixed"), hand=manual(g, "conditional"),
                      extra=manual(g, "always"), greedy=immediate(g, 7))


def compare():
    counts = []
    for i, (g, tables) in enumerate(programs()):
        stats = {k: [0]*4 for k in ("simple", "hand", "extra")}
        for a, b, c in product((0, 1), repeat=3):
            votes = (a, 0, 0, 0, 0, b, c)+(0,)*5
            outputs = {k: execute(tables[k], votes) for k in ("fixed", "once", *stats)}
            ref = offline(*g, outputs["fixed"][0])[0]
            for k, (masks, route, tests) in outputs.items():
                optimum = offline(*g, masks)[0]
                cost = evaluate(*g, masks, route)
                if k in stats:
                    stats[k][0] += cost > optimum
                    stats[k][1] += cost > ref
                    stats[k][2] = max(stats[k][2], cost-optimum)
                    stats[k][3] = max(stats[k][3], cost-ref)
                else:
                    assert cost == optimum <= ref
            for k, routed in (("fixed", "simple"), ("once", "hand")):
                assert outputs[k][0] == outputs[routed][0]
                assert outputs[k][2] == outputs[routed][2]
            assert outputs["extra"][0][6] == 7*c
        counts.append(stats)
    assert len(counts) == 24
    for k in counts[0]:
        rows = [s[k] for s in counts]
        print("manual", k, "affected profiles", sum(x[0] > 0 for x in rows),
              sum(x[1] > 0 for x in rows), "worst", max(x[2] for x in rows),
              max(x[3] for x in rows), "last", rows[-1])


if __name__ == "__main__":
    compare()
