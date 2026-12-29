"""Compile a short custom chain from measured prices and inspect one vote stream."""
import argparse
import json
from pathlib import Path

from layout_deploy import bind
from layout_feedback_table import compile_feedback
from layout_lookahead import evaluate, offline
from layout_protect import protect
from layout_reactive import cheapest_reference, shared


def natural(x):
    return type(x) is int and x >= 0


def layer(records, size):
    """Keep the cheapest kernel per exit, sorted by layout for the offline solver."""
    best = [[{} for _ in range(size)] for _ in range(2)]
    seen = set()
    for entry, mask, dest, kernel, price in records:
        if not all(map(natural, (entry, mask, dest, kernel, price))):
            raise ValueError("use nonnegative integers for all transition fields")
        if entry > 1 or dest > 1 or mask >= size or kernel >= 255:
            raise ValueError("unknown layout, mask or byte kernel identifier")
        key = entry, mask, kernel
        if key in seen:
            raise ValueError("ambiguous kernel identifier for an entry and mask")
        seen.add(key)
        option = price, dest, kernel
        row = best[entry][mask]
        row[dest] = min(option, row.get(dest, option))
    if any(not entry for row in best for entry in row):
        raise ValueError("every entry layout needs a transition for every mask")
    return [[[choices[k] for k in sorted(choices)] for choices in row] for row in best]


def configuration(source, size):
    end, start = tuple(source["terminal"]), source["initial"]
    if len(end) != 2 or not all(map(natural, end)) or not natural(start) or start > 1:
        raise ValueError("expected two terminal prices and one initial layout")
    layers = [layer(records, size) for records in source["layers"]]
    return layers, end, start


def trace(blob, votes):
    state = 0
    masks, kernels = [], []
    for i, bit in enumerate(votes):
        j = 6*state+3*int(bit)
        mask, kernel, state = blob[j:j+3]
        if (state == 255) != (i == len(votes)-1):
            raise ValueError("invalid terminal step")
        masks.append(mask)
        kernels.append(kernel)
    return tuple(masks), kernels


def compile_input(data, profile, votes, positions):
    size = data["masks"]
    if not natural(size) or size not in (2, 4, 8):
        raise ValueError("use one to three bits per mask")
    allowed = tuple(data.get("allowed", range(size)))
    if 0 not in allowed or not all(natural(m) and m < size for m in allowed):
        raise ValueError("allowed masks must include zero and be in range")
    if len(allowed) != len(set(allowed)):
        raise ValueError("repeated mask")
    games = {k: configuration(v, size) for k, v in data["profiles"].items()}
    if not games or profile not in games:
        raise ValueError("select one of the listed profiles")
    if not votes or set(votes)-set("01") or any(len(g[0]) != len(votes) for g in games.values()):
        raise ValueError("supply one vote per block with equal lengths on all profiles")
    incumbent = data.get("incumbent")
    if incumbent is not None and not all(natural(m) and m in allowed for m in incumbent):
        raise ValueError("incumbent must use allowed masks")
    plan, policies, tables = compile_feedback(list(games.values()), allowed, incumbent)
    local = tables[list(games).index(profile)]
    game = games[profile]
    blobs = {name: protect(bind(local, p), plan, positions) for name, p in policies.items()}
    old, _ = trace(blobs["fixed"], votes)
    reference = offline(*game, old)[0]
    output = {"profile": profile, "votes": votes, "incumbent": plan}
    for key, blob in blobs.items():
        masks, kernels = trace(blob, votes)
        value = evaluate(*game, masks, kernels)
        k = None if old == masks else shared(old, masks)
        cap = reference if k is None else cheapest_reference(game, old[:k], plan)
        if value != offline(*game, masks)[0] or value > reference:
            raise ArithmeticError("failed comparison with an offline optimum")
        if key == "feedback" and value > cap:
            raise ArithmeticError("failed independent-vote bound")
        output[key] = dict(masks=masks, kernels=kernels, first_change=k,
                           price=value, reference_floor=cap, bytes=len(blob))
    return output, blobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prices", type=Path)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--votes", required=True)
    parser.add_argument("--protect", type=int, action="append", default=[],
                        help="force FP32 at this one-based optional position")
    parser.add_argument("--policy", choices=("fixed", "matched", "feedback"), default="feedback")
    parser.add_argument("--output", type=Path, help="write the selected policy to a new file")
    args = parser.parse_args()
    try:
        data = json.loads(args.prices.read_text())
        output, blobs = compile_input(data, args.profile, args.votes, args.protect)
        if args.output:
            with args.output.open("xb") as stream:
                stream.write(blobs[args.policy])
    except (OSError, KeyError, TypeError, ValueError) as e:
        parser.error(str(e))
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
