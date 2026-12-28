"""Check individual deadline obstructions and matching schedules without CP-SAT."""

import json
from pathlib import Path
import sys

from pbqp_loss_bound import Certificate, bits, verify
from pbqp_minimax_check import timetable
from pbqp_preserve_check import load, requirements


def exclude_hard(proof, state):
    """Branch on an unpaid hard deadline with the fewest potential winners."""
    _, _, fixed, groups = state
    missing = proof.hard & ~fixed
    assert missing, "the assigned deadlines survive the cut test"
    i = min(bits(missing), key=lambda k: sum(bool(g & (1 << k)) for g in groups))
    for child in proof.assign(state, i):
        exclude_hard(proof, child)


def check(source):
    data = load()
    base = source.with_name("preserve.json")
    original = json.loads(base.read_bytes())
    graph_ids = json.loads(source.with_name("minimax.json").read_bytes())["5"]["core"]["graphs"]
    hard, soft = requirements(data, original)
    remaining = verify(base) - original["preserved"].keys()
    extra = json.loads(source.read_bytes())
    for record in [original, *extra["schedules"]]:
        early = record["preserved"]
        assert early.keys() <= soft.keys()
        if record is not original:
            assert early.keys() <= remaining
            remaining -= early.keys()
        obligations = hard | {g: soft[g] for g in early}
        times = timetable(obligations, record["required"] | early, 4)
        for g, (deadline, options) in obligations.items():
            assert any(len(times[j]) >= w and times[j][w-1] <= deadline
                       for j, w in options.items())
        print("individual schedule", len(early), flush=True)
    assert sorted(remaining) == extra["remaining"]
    assert len(remaining) == 3
    proof = Certificate(hard, soft, original["history"][-1][0])
    cuts = tuple(extra["cuts"])
    assert sorted(set(cuts)) == list(cuts) and set(proof.cuts) <= set(cuts)
    proof = Certificate(hard, soft, cuts)
    proof.seed(hard, graph_ids)
    for i in bits(proof.soft):
        if proof.labels[i] in remaining:
            for state in proof.cases:
                for child in proof.assign(state, i):
                    exclude_hard(proof, child)
            print("excluded", proof.labels[i], proof.stats, flush=True)
    print("526 forced losses and 52 additional joint losses")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
