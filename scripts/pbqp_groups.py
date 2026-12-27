"""Cross-check variable-size, mixed-precision PBQP frontiers on measured graphs."""

import argparse
import itertools
import json
import math
from pathlib import Path
from statistics import median
import subprocess

import numpy as np


def coefficients(record, levels):
    gram = np.array(record["gram"])
    weights = record["weights"]
    n = len(weights)
    assert gram.shape == (2*n+1, 2*n+1)
    # Site-major labels. The raw traces are in A4-then-A6 order.
    ids = [[0, 1+i] if levels == 2 else [0, 1+n+i, 1+i] for i in range(n)]
    unary = np.zeros((n, levels), dtype=np.int64)
    pair = np.zeros((n, n, levels, levels), dtype=np.int64)
    for i, labels in enumerate(ids):
        for a, ia in enumerate(labels[1:], 1):
            unary[i, a] = round((gram[ia, ia]+2*gram[0, ia])*1e12)
            for j in range(i+1, n):
                for b, ib in enumerate(ids[j][1:], 1):
                    pair[i, j, a, b] = round(2*gram[ia, ib]*1e12)
    return weights, unary, pair


def stream(weights, unary, pair):
    n, levels = unary.shape
    body = [n, levels, *weights]
    for i in range(n):
        for a in range(1, levels):
            for j in range(i, n):
                for b in range(a if i == j else 1, levels):
                    body.append(unary[i, a] if i == j and a == b else pair[i, j, a, b])
    return " ".join(map(str, body))


def score(unary, pair, choices):
    return sum(int(unary[i, a]) + sum(int(pair[j, i, b, a])
                                     for j, b in enumerate(choices[:i]))
               for i, a in enumerate(choices))


def solve(program, data, repeats, timeout):
    weights, unary, pair = data
    text = stream(*data)
    result = subprocess.run([program, str(repeats)], input=text, text=True, timeout=timeout,
                            capture_output=True, check=True)
    plans, groups, timing, sequence, counts = {}, [], {1: [], 4: []}, [], set()
    for line in result.stdout.splitlines():
        label, *values = line.split()
        fields = list(map(int, values))
        if label == "point":
            b, value, *choices = fields
            assert b not in plans and len(choices) == len(weights)
            assert sum(a*w for a, w in zip(choices, weights)) == b
            assert score(unary, pair, choices) == value
            plans[b] = dict(cost=value, choices=choices)
        elif label == "group":
            groups.append(fields)
        else:
            assert label == "run"
            r, threads, count, *phases = fields
            assert r == len(timing[threads])
            timing[threads].append(phases)
            sequence.append(threads)
            counts.add(count)
    assert list(plans) == list(range(1+sum(weights)*(unary.shape[1]-1)))
    assert len(counts) == 1 and len(sequence) == 2*repeats
    times = {key: median(map(sum, data)) for key, data in timing.items()}
    ratios = np.sum(timing[1], axis=1)/np.sum(timing[4], axis=1)
    return dict(groups=groups, plans=plans, probes=counts.pop(), trials=timing, order=sequence,
                median_ns=times, speedup=float(np.median(ratios)),
                surviving=math.prod(g[-1] for g in groups))


def induced_check(program, data):
    # All choices of the other layers are A8. Enumerate two complete
    # subproblems on measured coefficients, with no dominance predicate.
    weights, unary, pair = data
    cases = []
    sizes = {2: 12, 3: 8}
    levels = unary.shape[1]
    k = sizes[levels]
    for start in (0, 9):
        indexes = list(range(start+9-k//2, start+9+k//2))
        w = [weights[i] for i in indexes]
        scale = math.gcd(*w)
        w = [v//scale for v in w]
        u = unary[indexes]
        p = pair[indexes][:, indexes]
        reference = {}
        for plan in itertools.product(range(levels), repeat=k):
            b = sum(x*y for x, y in zip(plan, w))
            value = score(u, p, plan)
            key = (value, plan)
            if b not in reference or key < reference[b]:
                reference[b] = key
        actual = solve(program, (w, u, p), 1, 10)
        assert reference == {b: (r["cost"], tuple(r["choices"])) for b, r in actual["plans"].items()}
        cases.append(dict(start=start, sites=indexes, budgets=len(reference), plans=levels**k))
    return cases


def main(program, root, dest):
    dest.mkdir(exist_ok=True)
    for name in ("taesd3", "taef1", "taeqi2_1", "taesana"):
        source = json.loads((root / f"{name}.json").read_text())
        output = {}
        for levels in (2, 3):
            data = coefficients(source, levels)
            checks = induced_check(program, data)
            try:
                run = solve(program, data, 3 if name == "taesana" else 15, 120)
            except subprocess.TimeoutExpired as e:
                sizes = (e.stderr or b"").decode()
                output[levels] = dict(status="timeout", checks=checks, detail=sizes)
                continue
            except subprocess.CalledProcessError as e:
                if "table memory budget exhausted" not in e.stderr:
                    print(e.stderr, flush=True)
                    raise
                output[levels] = dict(status="memory limit", checks=checks)
                continue
            if levels == 2:
                groups = [[d["weight"], d["size"], 2**d["size"], d["plain"], d["conditioned"]]
                          for d in source["domains"]]
                assert groups == run["groups"]
            output[levels] = dict(status="solved", checks=checks, **run)
            print(name, levels, run["groups"], run["probes"], run["median_ns"], flush=True)
        assert output[2]["status"] == "solved"
        (dest / f"{name}.json").write_text(json.dumps(output) + "\n")
    for path, args in [("cpu", ["lscpu"]), ("compiler", ["g++", "--version"])]:
        (dest / f"{path}.txt").write_text(subprocess.check_output(args, text=True).rstrip()+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program")
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    main(args.program, args.root, args.dest)
