"""Compile and inspect price-checked binary dispatch from the paper's tables."""
import argparse
from pathlib import Path

from layout_branches import profiles
from layout_cheapest import minimum
from layout_dominance import synthesize
from layout_lookahead import evaluate
from layout_portable import common, greatest, labeled
from layout_price_guard import Prices
from layout_veto import replay


def compile_pair(games, allowed, incumbent=None):
    """Use one profile for an invocation. Do not mix tables mid-stream."""
    tables = [greatest(g)[0] for g in games]
    menus = common(tables)
    n = len(games[0][0])
    if incumbent is None:
        local = [Prices(g, t, (0,)*n) for g, t in zip(games, tables, strict=True)]
        incumbent = minimum(local, menus, allowed, n)["plan"]
    if len(incumbent) != n:
        raise ValueError("the incumbent needs one mask per block")
    reachable = {len(menus)-1}
    for m in incumbent:
        if m not in allowed:
            raise ValueError("an incumbent mask is outside the alphabet")
        reachable = {menus[s][a] for s in reachable for a in (0, m)}
        if None in reachable:
            raise ValueError("some veto stream makes the incumbent infeasible")
    program, _ = synthesize(games, menus, incumbent, allowed)
    return incumbent, program, tables


def bind(table, program):
    """Fuse the common approval program with the selected local kernels."""
    queue = [(0, 0)]
    index = {queue[0]: 0}
    out = bytearray()
    for s, t in queue:
        row = program[s]
        if row[1][0] == 0:
            assert row[0] == row[1]
        for m, dest in row:
            k, u = table.issue(t, m)
            assert (dest is None) == (u is None)
            target = 255
            if dest is not None:
                key = dest, u
                if key not in index:
                    index[key] = len(queue)
                    queue.append(key)
                target = index[key]
            if not (0 <= k < 255 and 0 <= m < 255 and (dest is None or target < 255)):
                raise ValueError("select a wider encoding")
            out.extend((m, k, target))
    return bytes(out)


def fixed_program(plan):
    return [((0, i+1 if i+1 < len(plan) else None),
             (m, i+1 if i+1 < len(plan) else None)) for i, m in enumerate(plan)]


def programs():
    base, extra = profiles()
    all_games = {**base, **extra, **labeled()}
    games = list(all_games.values())
    bundles = [{}, {}]
    for key, group in (("primary", games[-2:]), ("full", games)):
        for mode, allowed in (("block", (0, 7)), ("mixed", range(8))):
            plan, program, tables = compile_pair(group, allowed)
            for bundle, t in zip(bundles, tables[-2:], strict=True):
                name = key+"_"+mode
                fixed = bind(t, fixed_program(plan))
                new = bind(t, program)
                bundle[name+"_fixed"] = fixed
                if name == "primary_mixed":
                    assert fixed == new
                else:
                    bundle[name+"_safe"] = new
    for i, (game, bundle) in enumerate(zip(games[-2:], bundles, strict=True), 1):
        yield i, game, bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, choices=[1, 2], default=2)
    parser.add_argument("--scope", choices=["primary", "full"], default="full")
    parser.add_argument("--mode", choices=["block", "mixed"], default="mixed")
    parser.add_argument("--votes", default="111111111111",
                        help="twelve approvals in execution order, 0 vetoes INT8")
    parser.add_argument("--output", type=Path, help="write the replacement byte table")
    args = parser.parse_args()
    if len(args.votes) != 12 or set(args.votes)-set("01"):
        parser.error("supply exactly twelve binary votes")
    votes = int(args.votes[::-1], 2)
    _, game, bundle = list(programs())[args.threads-1]
    prefix = args.scope+"_"+args.mode
    old = bundle[prefix+"_fixed"]
    new = bundle.get(prefix+"_safe", old)
    for name, blob in (("fixed", old), ("replacement", new)):
        masks, kernels = replay(blob, votes)
        print(name, len(blob), "bytes")
        print("masks", *masks)
        print("kernels", *kernels)
        print("profiled ns", evaluate(*game, masks, kernels))
    if args.output:
        with args.output.open("xb") as stream:
            stream.write(new)


if __name__ == "__main__":
    main()
