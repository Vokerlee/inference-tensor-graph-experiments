"""Independently verify one- and two-position barriers on the nine known misses."""

import json
from pathlib import Path
import subprocess
import sys

from pbqp_escape import archive
from pbqp_census import score


def check(data, start, route, radius):
    assert route[0] == start and score(data, route[-1]) < score(data, start)
    for x, y in zip(route, route[1:]):
        assert 1 <= sum(a != b for a, b in zip(x, y, strict=True)) <= radius
    return max(score(data, x) for x in route)


def ceiling(data, x, y, radius):
    # First restrict changes to a known better endpoint. This gives
    # a valid upper bound and never restricts the certification search.
    changed = [i for i in range(9) if x[i] != y[i]]
    labels, peak, prev = [], [], []
    for mask in range(1 << len(changed)):
        z = x.copy()
        bits = [1 << j for j in range(len(changed)) if mask & (1 << j)]
        for bit in bits:
            i = changed[bit.bit_length()-1]
            z[i] = y[i]
        labels.append(z)
        val = score(data, z)
        if not mask:
            peak.append(val)
            prev.append(None)
            continue
        choices = [mask ^ b for b in bits]
        if radius == 2:
            choices.extend(mask ^ a ^ b for a in bits for b in bits if a < b)
        parent = min(choices, key=peak.__getitem__)
        prev.append(parent)
        peak.append(max(val, peak[parent]))
    route, k = [], len(labels)-1
    while k is not None:
        route.append(labels[k])
        k = prev[k]
    return route[::-1]


def measure(data, record, radius):
    x, ref = record["before"], record["pair"]
    route = ceiling(data, x, record["witness"]["after"], radius)
    upper = check(data, x, route, radius)
    start = sum(v*9**k for k, v in enumerate(x))
    body = " ".join(map(str, (start, radius, upper, *data)))
    output = subprocess.check_output(["./barrier"], text=True, input=body)
    reason, level, expanded, *nodes = output.split()
    if reason == "path":
        route = [[int(node)//9**k % 9 for k in range(9)] for node in reversed(nodes)]
        upper = check(data, x, route, radius)
    assert int(level) <= upper
    assert (reason == "limit") or (reason in ("path", "cut") and int(level) == upper)
    return dict(reason=reason, low=int(level)-ref, high=upper-ref, expanded=int(expanded),
                route=route, costs=[score(data, z) for z in route])


def main(root, dest):
    cases = {}
    escapes = json.loads((dest/"escape.json").read_text())
    for key, row, r in archive(root):
        if key in cases or r["pair"] == r["optimum"]:
            continue
        one, two = [measure(row.data, r, k) for k in (1, 2)]
        earlier = escapes[key]["diagnostic"]
        if "barrier" in earlier:
            assert one["low"] == one["high"] == earlier["barrier"]
        else:
            assert one["high"] >= earlier["lower_bound"]
        assert two["low"] <= one["high"]
        cases[key] = dict(one=one, two=two)
    assert len(cases) == 9
    (dest/"barriers.json").write_text(json.dumps(cases)+"\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:3]))
