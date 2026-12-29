"""Cap extra votes in a final FP32 segment or throughout the chain."""
import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path

from layout_apply import configuration, natural, trace
from layout_deploy import bind
from layout_insertions import compile_insertions
from layout_lookahead import offline
from layout_portable import common, greatest


def accepts(rows, word):
    state = len(rows)-1
    for m in word:
        state = rows[state][m]
        if state is None:
            return False
    return state == 0


def opportunities(games, rows, plan, mask, veto):
    """Eligible sites after each reachable, unchanged prefix of issued masks."""
    n = len(plan)
    cut = max((i for i, h in enumerate(plan, 1) if h), default=0)
    eligible = {}
    for prefix in product(*[(0, h) if h else (0,) for h in plan[:cut]]):
        base = prefix+(0,)*(n-cut)
        if not accepts(rows, base):
            raise ValueError("the fixed schedule fails on some votes")
        ceilings = [offline(*g, base)[0] for g in games]
        sites = []
        for i in range(cut, n):
            if i+1 in veto:
                continue
            word = base[:i]+(mask,)+base[i+1:]
            if accepts(rows, word) and all(offline(*g, word)[0] <= cap
                                          for g, cap in zip(games, ceilings, strict=True)):
                sites.append(i+1)
        eligible[prefix] = tuple(sites)
    return cut, eligible


def compile_tail(games, plan, mask, budget, veto=()):
    """Maximize covered streams under a uniform, per-input bound on extra votes."""
    if not natural(budget) or not natural(mask) or mask == 0 or not plan or not games:
        raise ValueError("use a nonnegative test budget, a nonzero mask and a nonempty schedule")
    if any(not natural(m) for m in plan) or any(not natural(i) or not 1 <= i <= len(plan)
                                               or plan[i-1] for i in veto):
        raise ValueError("protect only positions at which the reference is zero")
    for layers, _, _ in games:
        if len(layers) != len(plan) or any(max(m, mask) >= len(t[0])
                                           for t, m in zip(layers, plan, strict=True)):
            raise ValueError("check the mask alphabet and number of blocks")
    tables = [greatest(g)[0] for g in games]
    cut, eligible = opportunities(games, common(tables), plan, mask, set(veto))
    n = len(plan)
    signatures = {}

    def visit(i, prefix, choices):
        if i == n:
            return None
        if i < cut:
            m = plan[i]
            no = visit(i+1, prefix+(0,), ())
            yes = visit(i+1, prefix+(m,), ()) if m else no
        else:
            if i == cut:
                choices = eligible[prefix][:budget]
            m = mask if choices and choices[0] == i+1 else 0
            no = visit(i+1, prefix, choices[1:] if m else choices)
            yes = visit(i+1, prefix, ()) if m else no
        return signatures.setdefault(((0, no), (m, yes)), len(signatures))

    initial = visit(0, (), ())
    assert initial == len(signatures)-1
    program = [[(m, None if d is None else initial-d) for m, d in row]
               for row in reversed(signatures)]
    blobs = [bind(t, program) for t in tables]
    counts = Counter(len(x) for x in eligible.values())
    prefix_factor = 2**cut // len(eligible)
    changed = sum(freq*((1 << (n-cut))-(1 << (n-cut-min(k, budget))))
                  for k, freq in counts.items())*prefix_factor
    return dict(cut=cut, offers=dict(counts), tests_for_full_coverage=max(counts),
                changed=changed, streams=1 << n), blobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prices", type=Path)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--mask", type=int, required=True)
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--anywhere", action="store_true",
                        help="also allow optional tests before or between fixed commitments")
    parser.add_argument("--protect", type=int, action="append", default=[])
    parser.add_argument("--votes", help="optional test word of binary approvals")
    parser.add_argument("--output", type=Path, help="new file for the selected table")
    args = parser.parse_args()
    try:
        data = json.loads(args.prices.read_text())
        plan, size = data["incumbent"], data["masks"]
        if not natural(size) or size not in (2, 4, 8):
            raise ValueError("expected one to three bits")
        if not {0, args.mask, *plan}.issubset(data.get("allowed", range(size))):
            raise ValueError("the requested masks must be allowed")
        games = {k: configuration(v, size) for k, v in data["profiles"].items()}
        if args.profile not in games:
            raise ValueError("select one of the listed profiles")
        compiler = compile_insertions if args.anywhere else compile_tail
        report, blobs = compiler(list(games.values()), plan, args.mask, args.budget, args.protect)
        blob = blobs[list(games).index(args.profile)]
        if args.votes is not None:
            if len(args.votes) != len(plan) or set(args.votes)-set("01"):
                raise ValueError("supply one vote bit per block")
            report["masks"], report["kernels"] = trace(blob, args.votes)
        if args.output:
            with args.output.open("xb") as stream:
                stream.write(blob)
    except (OSError, KeyError, TypeError, ValueError) as e:
        parser.error(str(e))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
