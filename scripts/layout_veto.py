"""Translate a common veto policy into small profile-specific binary tables.

Each node has two entries. Each entry stores one byte per field in order
(mask, kernel, next state), with 255 reserved for the end of inference.
"""
from layout_branches import profiles
from layout_portable import common, greatest, labeled
from layout_upgrade import compile_upgrade, fixed, units


def fuse(rows, table, policy):
    queue = [(len(rows)-1, 0, 0)]
    index = {queue[0]: 0}
    out = bytearray()
    for s, local, depth in queue:
        for m in (0, policy(s, depth)):
            k, t = table.issue(local, m)
            following = rows[s][m]
            assert following is not None and (following == 0) == (t is None)
            target = 255
            if following:
                key = following, t, depth+1
                if key not in index:
                    index[key] = len(queue)
                    queue.append(key)
                target = index[key]
                if target >= 255:
                    raise ValueError("use a wider state encoding")
            out.extend((m, k, target))
    return bytes(out)


def programs():
    base, extra = profiles()
    games = {**base, **extra, **labeled()}
    tables = [greatest(game)[0] for game in games.values()]
    fleet = common(tables)
    pair = common(tables[-2:])
    whole = (0, 7)
    mixed = range(8)
    methods = {}

    def add(rows, name, alphabet):
        _, plan = fixed(rows, alphabet)
        _, improved = compile_upgrade(rows, plan, alphabet)
        methods[name+"_fixed"] = rows, lambda s, i: plan[i]
        methods[name+"_upgrade"] = rows, lambda s, i: improved[s]

    add(fleet, "block", whole)
    add(fleet, "mixed", mixed)
    add(pair, "pair", mixed)
    methods["greedy"] = fleet, lambda s, i: max(
        (m for m in mixed if fleet[s][m] is not None), key=lambda m: (units(m), m))
    for j in (1, 2):
        name = f"checked-{j}"
        table = tables[j-3]
        rows = common([table])
        bundle = {key: fuse(r, table, f) for key, (r, f) in methods.items()}
        bundle["local"] = fuse(rows, table, lambda s, i: max(
            (m for m in mixed if rows[s][m] is not None), key=lambda m: (units(m), m)))
        yield j, games[name], bundle


def replay(blob, votes):
    s = 0
    masks, route = [], []
    for i in range(12):
        pos = 6*s+3*((votes >> i) & 1)
        m, k, s = blob[pos:pos+3]
        assert (s == 255) == (i == 11)
        masks.append(m)
        route.append(k)
    return masks, route
