"""Check exchange implications with an independent binary CP-SAT model."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import random
from statistics import median
import subprocess
import time

import numpy as np
from ortools.sat.python import cp_model

from pbqp_frontier import site_model


BUDGETS = (0, 64, 127, 190, 254, 317, 381)
WEIGHTS = [4**(i//9) for i in range(30)]
REPEATS = 7


def implications(q):
    result = []
    for i, wi in enumerate(WEIGHTS):
        for j, wj in enumerate(WEIGHTS):
            if wi != wj or i == j:
                continue
            worst = q[j][j] - q[i][i] + sum(
                max(0, q[min(j, t)][max(j, t)] - q[min(i, t)][max(i, t)])
                for t in range(30) if t != i and t != j)
            if worst < 0:
                result.append((i, j))
    return result


def build(q, b, filtered):
    m = cp_model.CpModel()
    x = [m.new_bool_var(f"x{i}") for i in range(30)]
    m.add(sum(w*v for w, v in zip(WEIGHTS, x)) == b)
    terms = [v*q[i][i] for i, v in enumerate(x)]
    for i in range(30):
        for j in range(i+1, 30):
            if not q[i][j]:
                continue
            z = m.new_bool_var(f"y{i}_{j}")
            m.add_implication(z, x[i])
            m.add_implication(z, x[j])
            m.add_bool_or([~x[i], ~x[j], z])
            terms.append(z*q[i][j])
    if filtered:
        for i, j in implications(q):
            m.add_implication(x[i], x[j])
    m.minimize(sum(terms))
    return m, x


def trial(q, budget, filtered, optimum):
    start = time.perf_counter_ns()
    model, bits = build(q, budget, filtered)
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = 708
    solver.parameters.max_time_in_seconds = 2.0
    solver.parameters.max_deterministic_time = 0.25
    prepared = time.perf_counter_ns()
    status = solver.solve(model)
    done = time.perf_counter_ns()
    assert status in (cp_model.OPTIMAL, cp_model.FEASIBLE, cp_model.UNKNOWN)
    info = dict(build_ns=prepared-start, solve_ns=done-prepared, status=solver.status_name(status),
                branches=solver.num_branches, conflicts=solver.num_conflicts,
                bound=solver.best_objective_bound, deterministic=solver.response_proto.deterministic_time)
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        sites = [i for i, v in enumerate(bits) if solver.value(v)]
        assert sum(WEIGHTS[i] for i in sites) == budget
        score = sum(q[i][j] for i in sites for j in sites if i <= j)
        assert score == round(solver.objective_value) and score >= optimum
        if status == cp_model.OPTIMAL:
            assert score == optimum
        info.update(sites=sites, score=score)
    return info


def run(q, exact):
    jobs = [(b, mode) for b in BUDGETS for mode in ("plain", "filtered")]
    rng = random.Random(1601)
    results = {b: {mode: [] for mode in ("plain", "filtered")} for b in BUDGETS}
    orders = []
    for r in range(-1, REPEATS):
        rng.shuffle(jobs)
        if r >= 0:
            orders.append(jobs.copy())
        for b, mode in jobs:
            value = trial(q, b, mode == "filtered", exact[str(b)]["cost"])
            if r >= 0:
                results[b][mode].append(value)
    stats = {}
    for mode in ("plain", "filtered"):
        runs = [row for b in BUDGETS for row in results[b][mode]]
        by_budget = {b: results[b][mode] for b in BUDGETS}
        stats[mode] = dict(total=len(runs), certified=sum(r["status"] == "OPTIMAL" for r in runs),
                           sum_median_ns=sum(median(r["build_ns"]+r["solve_ns"] for r in group)
                                             for group in by_budget.values()),
                           budgets={b: dict(solve=median(r["solve_ns"] for r in v),
                                            branches=median(r["branches"] for r in v),
                                            certified=sum(r["status"] == "OPTIMAL" for r in v))
                                    for b, v in by_budget.items()})
    return dict(implications=implications(q), trials=results, orders=orders, stats=stats)


def main(root, dest):
    dest.mkdir(exist_ok=True)
    for name in ("taesd", "taesdxl"):
        gram = json.loads((root / "2026-12-27-pbqp-anchor" / f"{name}.json").read_text())
        ref = root / "2026-12-27-pbqp-domains" / "direct" / f"{name}.json"
        data = run(site_model(gram).tolist(), json.loads(ref.read_text())["plans"])
        data["ortools"] = version("ortools")
        (dest / f"{name}.json").write_text(json.dumps(data) + "\n")
    (dest / "cpu.txt").write_text(subprocess.check_output(["lscpu"], text=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    main(args.root, args.dest)
