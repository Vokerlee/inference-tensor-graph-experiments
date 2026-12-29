"""Compile an approval table that can run without a reference inference.

Only the observed votes are needed at run time. The CLI also reports the
minimum counterfactual reference price when later votes are unconstrained.
This is a price-table comparison, not a bound on elapsed time or accuracy.
"""
import argparse
from pathlib import Path

from layout_branches import profiles
from layout_deploy import bind, compile_pair, fixed_program
from layout_lookahead import evaluate
from layout_portable import common, labeled
from layout_reactive import cheapest_reference, robust, shared
from layout_veto import replay


def compile_feedback(games, allowed, incumbent=None):
    """Return one mask program per comparison rule and local kernel tables."""
    plan, matched, tables = compile_pair(games, allowed, incumbent)
    feedback, _ = robust(games, common(tables), plan, allowed)
    return plan, dict(fixed=fixed_program(plan), matched=matched, feedback=feedback), tables


def compile_study(threads=2, mode="block", scope="full"):
    base, extra = profiles()
    games = list({**base, **extra, **labeled()}.values())
    if scope == "primary":
        games = games[-2:]
    allowed = (0, 7) if mode == "block" else range(8)
    plan, programs, tables = compile_feedback(games, allowed)
    index = len(games)-2 + (threads-1)
    return games[index], plan, {k: bind(tables[index], p) for k, p in programs.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, choices=[1, 2], default=2)
    parser.add_argument("--mode", choices=["block", "mixed"], default="block")
    parser.add_argument("--scope", choices=["primary", "full"], default="full")
    parser.add_argument("--votes", default="000001111111", help="approval bits in block order")
    parser.add_argument("--output", type=Path, help="new file for the feedback table")
    args = parser.parse_args()
    if len(args.votes) != 12 or set(args.votes)-set("01"):
        parser.error("supply exactly twelve binary votes")
    game, plan, bundle = compile_study(args.threads, args.mode, args.scope)
    votes = int(args.votes[::-1], 2)
    ref = tuple(replay(bundle["fixed"], votes)[0])
    for key, blob in bundle.items():
        masks, kernels = replay(blob, votes)
        word = tuple(masks)
        cost = evaluate(*game, word, kernels)
        k = len(plan) if word == ref else shared(ref, word)
        limit = cheapest_reference(game, ref[:k], plan)
        print(key, len(blob), "bytes")
        print("masks", *masks)
        print("kernels", *kernels)
        print("profiled ns", cost, "minimum reference ns", limit,
              "last common vote", k, "within limit", cost <= limit)
        if key == "feedback":
            assert cost <= limit
    if args.output:
        with args.output.open("xb") as stream:
            stream.write(bundle["feedback"])


if __name__ == "__main__":
    main()
