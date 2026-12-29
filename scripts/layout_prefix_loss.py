"""Price a single FP32-to-low-precision insertion after the last commitment.

Keep every physical transition until the switch. If it is accepted, run
the returned minimum-price suffix, including restoration in the price.
A price bound on the issued word and a cap relative to the incumbent
are distinct tests. This module reports the tight threshold for both.
"""
import argparse
from itertools import product
import json
from pathlib import Path

from layout_apply import configuration, natural
from layout_lookahead import offline
from layout_portable import greatest
from layout_price_guard import Prices


def offers(games, plan, mask, veto=()):
    if not games or not plan or not natural(mask) or mask == 0:
        raise ValueError("supply profiles, a fixed plan and a nonzero mask")
    if any(not natural(m) for m in plan):
        raise ValueError("invalid commitment")
    n = len(plan)
    cut = max((i for i, h in enumerate(plan, 1) if h), default=0)
    if any(not natural(i) or not cut < i <= n for i in veto):
        raise ValueError("protect only positions after the final commitment")
    prices = {}
    for key, g in games.items():
        if len(g[0]) != n or any(max(m, mask) >= len(t[0]) for t, m in zip(g[0], plan, strict=True)):
            raise ValueError("inconsistent chain or alphabet")
        prices[key] = Prices(g, greatest(g)[0], plan)
    for prefix in product(*[(0, h) if h else (0,) for h in plan[:cut]]):
        ref = prefix+(0,)*(n-cut)
        base = {k: offline(*g, ref)[0] for k, g in games.items()}
        state = {k: p.initial for k, p in prices.items()}
        spent = {k: 0 for k in games}
        for i in range(n):
            if i >= cut and i+1 not in veto:
                word = ref[:i]+(mask,)+ref[i+1:]
                detail = {}
                for k, (layers, end, start) in games.items():
                    entry = state[k][1]
                    tail, kernels = offline(layers[i:], end, entry, word[i:])
                    cost = spent[k]+tail
                    optimum, _ = offline(layers, end, start, word)
                    assert optimum <= cost
                    detail[k] = dict(entry=entry, prefix=spent[k], kernels=kernels,
                                     price=cost, optimum=optimum, reference=base[k])
                excess = max(v["price"]-v["optimum"] for v in detail.values())
                increase = max(v["price"]-v["reference"] for v in detail.values())
                yield dict(prefix=prefix, block=i+1, excess=excess, increase=increase,
                           profiles=detail)
            for k, p in prices.items():
                step = p.move(i, state[k], ref[i])
                if step is None:
                    raise ValueError("the supplied schedule is not recoverable")
                cost, state[k] = step
                spent[k] += cost
        assert spent == base


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prices", type=Path)
    parser.add_argument("--mask", type=int, required=True)
    parser.add_argument("--protect", type=int, action="append", default=[])
    args = parser.parse_args()
    try:
        data = json.loads(args.prices.read_text())
        plan, size = data["incumbent"], data["masks"]
        if not natural(size) or size not in (2, 4, 8):
            raise ValueError("expected one to three bits")
        if not {0, args.mask, *plan}.issubset(data.get("allowed", range(size))):
            raise ValueError("the requested masks must be allowed")
        games = {k: configuration(v, size) for k, v in data["profiles"].items()}
        results = list(offers(games, plan, args.mask, args.protect))
    except (OSError, KeyError, TypeError, ValueError) as e:
        parser.error(str(e))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
