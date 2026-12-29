"""Check whether greedy whole-block dispatch is sufficient before synthesis.

Allow one nonzero mask at each unprotected position. A veto forces mask
zero. Compare three path classes in increasing order of freedom. Prices
are integers. Only the last greedy transition includes the terminal fee.
"""
import argparse
import json
from pathlib import Path


def alternatives(contract, split, approved, maximum):
    if contract == "feedback" and split:
        return (0, maximum) if maximum else (0,)
    if contract == "word" or not approved:
        return (approved,)
    return (0, approved)


def certificate(game, maxima, contract):
    """Maximize greedy cost minus competitor cost with at most eight states per cut."""
    layers, end, start = game
    if contract not in ("word", "matched", "feedback"):
        raise ValueError("unknown vote contract")
    frontier = {(start, start, False): 0}
    history = []
    for i, (table, limit) in enumerate(zip(layers, maxima, strict=True), 1):
        terminal = end if i == len(layers) else (0, 0)
        costs, parent = {}, {}
        for state, difference in frontier.items():
            p, q, split = state
            for m in ((0, limit) if limit else (0,)):
                here, f, kernel = min((c+terminal[x], x, k) for c, x, k in table[p][m])
                for other in alternatives(contract, split, m, limit):
                    for c, g, k in table[q][other]:
                        dest = f, g, split or m != other
                        value = difference+here-c-terminal[g]
                        if dest not in costs or value > costs[dest]:
                            costs[dest] = value
                            parent[dest] = state, (m, kernel, other, k)
        history.append(parent)
        frontier = costs
    state = max(frontier, key=frontier.get)
    gap = frontier[state]
    trace = []
    for parent in reversed(history):
        state, step = parent[state]
        trace.append(step)
    masks, kernels, other, route = zip(*reversed(trace))
    return dict(gap=gap, masks=masks, kernels=kernels, rival_masks=other, rival_kernels=route)


def screen(game, maxima):
    return {name: certificate(game, maxima, name) for name in ("word", "matched", "feedback")}


def main():
    from layout_apply import configuration, natural

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prices", type=Path)
    parser.add_argument("--mask", type=int, required=True, help="single mask allowed on approval")
    parser.add_argument("--protect", type=int, action="append", default=[],
                        help="external veto for both sides, one-based")
    args = parser.parse_args()
    try:
        data = json.loads(args.prices.read_text())
        size = data["masks"]
        if not natural(size) or size not in (2, 4, 8) or not 0 < args.mask < size:
            raise ValueError("choose a nonzero mask in the input alphabet")
        if not {0, args.mask}.issubset(data.get("allowed", range(size))):
            raise ValueError("both masks must be allowed")
        games = {k: configuration(v, size) for k, v in data["profiles"].items()}
        if not games or len({len(g[0]) for g in games.values()}) != 1:
            raise ValueError("supply profiles with the same nonzero length")
        n = len(next(iter(games.values()))[0])
        if n == 0 or any(i < 1 or i > n for i in args.protect):
            raise ValueError("check the chain length and protected positions")
        maxima = [0 if i in args.protect else args.mask for i in range(1, n+1)]
        print(json.dumps({k: screen(g, maxima) for k, g in games.items()}, indent=2))
    except (OSError, KeyError, TypeError, ValueError) as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
