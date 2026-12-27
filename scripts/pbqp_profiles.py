"""Compare exact volume profiles against direct suffix search on identical data."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from pbqp_groups import coefficients, score, stream


def ratio(a, b):
    paired = a/b
    rng = np.random.default_rng(108)
    boot = np.median(rng.choice(paired, (5000, len(paired))), axis=1)
    return [float(np.median(paired)), *np.quantile(boot, [.025, .975])]


def trial(program, model, levels, ref, rounds):
    weights, unary, pair = coefficients(model, levels)
    data = stream(weights, unary, pair)
    run = subprocess.run([program, str(rounds)], input=data, text=True, capture_output=True,
                         check=True, timeout=180)
    results, rows, calls, counts = {}, {}, [], {}
    points = []
    for line in run.stdout.splitlines():
        label, *values = line.split()
        if label == "point":
            budget, value, *choices = map(int, values)
            assert budget == len(points)
            assert sum(a*w for a, w in zip(choices, weights, strict=True)) == budget
            assert score(unary, pair, choices) == value
            assert ref[str(budget)] == dict(cost=value, choices=choices)
            points.append(line)
            continue
        assert label == "run"
        r, method, team, probes, *phase = map(int, values)
        key = ("plain", "profile")[method]+str(team)
        entries = rows.setdefault(key, [])
        assert r == len(entries) and len(phase) == 3 and min(phase) > 0
        assert counts.setdefault(method, probes) == probes
        entries.append(phase)
        calls.append(key)
    assert len(points) == len(ref) and len(rows) == 4 and len(calls) == rounds*4
    total = {}
    for key, times in rows.items():
        total[key] = np.sum(times, axis=1)
        results[key] = dict(trials=times, median_total_ns=float(np.median(total[key])))
    return dict(calls=calls, methods=results, probes=counts, budgets=len(points),
                witnesses=hashlib.sha256("\n".join(points).encode()).hexdigest(),
                ratios={f"{a}_over_{b}": ratio(total[a], total[b]) for a, b in
                        (("plain1", "profile1"), ("plain4", "profile4"),
                         ("profile1", "profile4"), ("plain1", "plain4"))})


def main(program, root, dest):
    dest.mkdir(exist_ok=True)
    for name in ("taesd3", "taef1", "taeqi2_1", "taesana"):
        source = json.loads((root / "2026-12-27-pbqp-sat/capture" / (name+".json")).read_text())
        curves = json.loads((root / "2026-12-27-pbqp-groups/indexed" / (name+".json")).read_text())
        for levels in (2, 3):
            run = trial(program, source, levels, curves[str(levels)]["plans"],
                        15 if name == "taesana" and levels == 3 else 31)
            print(name, levels, run["probes"], run["ratios"], flush=True)
            (dest / f"{name}-{levels}.json").write_text(json.dumps(run)+"\n")
    for path, args in [("cpu", ["lscpu"]), ("compiler", ["g++", "--version"])]:
        (dest / f"{path}.txt").write_text(subprocess.check_output(args, text=True).rstrip()+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    main(args.program.resolve(), args.root, args.dest)
