"""Compile one optional suffix change with a cap above the changed-word optimum."""
import argparse
import json
from pathlib import Path

from layout_apply import configuration, natural, trace
from layout_portable import greatest
from layout_prefix_loss import offers


def compile_program(games, plan, mask, profile, allowance, veto=()):
    if not natural(allowance) or profile not in games:
        raise ValueError("specify an existing profile and nonnegative price allowance")
    table = greatest(games[profile])[0]
    accepted = {(row["prefix"], row["block"]): row["profiles"][profile]["kernels"]
                for row in offers(games, plan, mask, veto)
                if row["increase"] <= 0 and row["excess"] <= allowance}
    cut = max((i for i, h in enumerate(plan, 1) if h), default=0)
    signatures = {}

    def add(a, b):
        return signatures.setdefault((a, b), len(signatures))

    def fixed(kernels):
        state = None
        for k in reversed(kernels):
            edge = (0, k, state)
            state = add(edge, edge)
        return state

    def visit(i, prefix, node):
        if i == len(plan):
            return None

        def step(m):
            k, t = table.issue(node, m)
            return m, k, visit(i+1, prefix+(m,) if i < cut else prefix, t)

        no = step(0)
        if plan[i]:
            yes = step(plan[i])
        elif (suffix := accepted.get((prefix, i+1))) is not None:
            yes = (mask, suffix[0], fixed(suffix[1:]))
        else:
            yes = no
        return add(no, yes)

    initial = visit(0, (), 0)
    if initial != len(signatures)-1 or len(signatures) > 255:
        raise ValueError("use a wider table encoding")
    data = bytearray()
    for row in reversed(signatures):
        for m, k, dest in row:
            if not 0 <= k < 255:
                raise ValueError("use a wider kernel identifier")
            data.extend((m, k, 255 if dest is None else initial-dest))
    return bytes(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prices", type=Path)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--mask", type=int, required=True)
    parser.add_argument("--protect", type=int, action="append", default=[])
    parser.add_argument("--allowance", type=int, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--votes")
    args = parser.parse_args()
    try:
        data = json.loads(args.prices.read_text())
        plan, size = data["incumbent"], data["masks"]
        if not natural(size) or size not in (2, 4, 8):
            raise ValueError("expected one to three bits")
        if not {0, args.mask, *plan}.issubset(data.get("allowed", range(size))):
            raise ValueError("the requested masks must be allowed")
        games = {k: configuration(v, size) for k, v in data["profiles"].items()}
        blob = compile_program(games, plan, args.mask, args.profile, args.allowance, args.protect)
        report = {"bytes": len(blob)}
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
