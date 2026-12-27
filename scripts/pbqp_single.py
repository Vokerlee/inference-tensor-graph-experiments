"""What does an exact plan cost when only one activation budget is requested?"""

import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from ortools.sat.python import cp_model

from pbqp_groups import coefficients, score, stream
from pbqp_profiles import ratio


def generic(data, budget, allowed):
    """Minimize the integer objective, with no supplied incumbent or cost cutoff."""
    weights, unary, pair = data
    count, width = unary.shape
    start = time.perf_counter_ns()
    model = cp_model.CpModel()
    choices = [model.new_int_var(0, width-1, "") for _ in weights]
    for first, rows in allowed.items():
        model.add_allowed_assignments(choices[first:first+len(rows[0])], rows)
    model.add(sum(w*x for w, x in zip(weights, choices, strict=True)) == budget)
    labels = [[model.new_bool_var("") for _ in range(width)] for _ in weights]
    terms = []
    for i, row in enumerate(labels):
        model.add_exactly_one(row)
        model.add(choices[i] == sum(a*x for a, x in enumerate(row)))
        for a in range(1, width):
            terms.append(int(unary[i, a])*row[a])
            for j in range(i+1, count):
                for b in range(1, width):
                    cost = int(pair[i, j, a, b])
                    if not cost:
                        continue
                    p = model.new_bool_var("")
                    model.add_multiplication_equality(p, [row[a], labels[j][b]])
                    terms.append(cost*p)
    model.minimize(sum(terms))
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = 97
    solver.parameters.max_time_in_seconds = 4
    before = time.perf_counter_ns()
    status = solver.solve(model)
    end = time.perf_counter_ns()
    assert status in (cp_model.OPTIMAL, cp_model.FEASIBLE, cp_model.UNKNOWN)
    outcome = dict(status=solver.status_name(status), build_ns=before-start, solve_ns=end-before,
                   bound=solver.best_objective_bound, branches=solver.num_branches)
    if status != cp_model.UNKNOWN:
        bits = [int(solver.value(x)) for x in choices]
        assert sum(a*w for a, w in zip(bits, weights, strict=True)) == budget
        value = score(unary, pair, bits)
        assert abs(solver.objective_value-value) < 0.1
        outcome.update(choices=bits, value=value)
    return outcome


def experiment(program, data, reference):
    weights, unary, pair = data
    run = subprocess.run([program], input=stream(*data), capture_output=True, timeout=100, text=True)
    if run.returncode:
        raise RuntimeError(run.stderr)
    events, allowed = {}, {}
    sequence = []
    for line in run.stdout.splitlines():
        kind, *items = line.split()
        if kind == "allow":
            first, *labels = map(int, items)
            allowed.setdefault(first, []).append(labels)
            continue
        assert kind == "point"
        b, repeat, method, build, index, walk, probes, cost, *choices = map(int, items)
        assert reference[str(b)] == dict(cost=cost, choices=choices)
        assert score(unary, pair, choices) == cost
        assert sum(a*w for a, w in zip(choices, weights, strict=True)) == b
        sequence.append((b, method))
        row = events.setdefault(b, dict(cost=cost, choices=choices, direct=[], profile=[]))
        records = row[("direct", "profile")[method]]
        assert repeat == len(records)
        records.append([build, index, walk, probes])

    assert len(events) == 3 and sum(len(r[0]) for r in allowed.values()) == len(weights)
    for budget, row in sorted(events.items()):
        durations = []
        for method in ("direct", "profile"):
            trials = np.asarray(row[method])
            assert trials.shape == (21, 4)
            times = trials[:, :3].sum(axis=1)
            durations.append(times)
            row[method+"_us"] = float(np.median(times)/1000)
        row["ratio"] = ratio(*durations)
        # One independent optimization per query. Do not rank timeouts as speeds.
        result = generic(data, budget, allowed)
        if "value" in result:
            assert result["value"] >= row["cost"]
        if result["status"] == "OPTIMAL":
            assert result["value"] == row["cost"]
        row["cp_sat"] = result
    return dict(order=sequence, domains={k:len(v) for k, v in allowed.items()}, runs=events)


def main(program, root, dest):
    dest.mkdir(exist_ok=True)
    for name in ("taesd3", "taef1", "taeqi2_1", "taesana"):
        source = json.loads((root / "2026-12-27-pbqp-sat/capture" / (name+".json")).read_text())
        curves = json.loads((root / "2026-12-27-pbqp-groups/indexed" / (name+".json")).read_text())
        for levels in (2, 3):
            run = experiment(program, coefficients(source, levels), curves[str(levels)]["plans"])
            (dest / f"{name}-{levels}.json").write_text(json.dumps(run)+"\n")
            print(name, levels, [r["cp_sat"]["status"] for r in run["runs"].values()], flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]), Path(sys.argv[3]))
