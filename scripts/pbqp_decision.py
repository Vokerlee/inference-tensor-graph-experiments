"""Look for a strictly better plan without using the grouped solver or its filters."""

import json
from pathlib import Path
import subprocess
import sys
import time

from ortools.sat.python import cp_model


def decision(source, levels, budget, row):
    """Use one-hot labels, rebuilding pair terms directly from the measured Gram."""
    gram = source["gram"]
    weights = source["weights"]
    sites = len(weights)
    label = [[0, 1+i] if levels == 2 else [0, sites+1+i, 1+i] for i in range(sites)]
    witness = row["choices"]
    assert sum(w*a for w, a in zip(weights, witness, strict=True)) == budget
    model = cp_model.CpModel()
    x = [[model.new_bool_var(f"x{i}_{a}") for a in range(levels)] for i in range(sites)]
    for domain in x:
        model.add_exactly_one(domain)
    model.add(sum(weight*a*x[i][a] for i, weight in enumerate(weights)
                  for a in range(1, levels)) == budget)
    score = 0
    contributions = []
    for i in range(sites):
        for a in range(1, levels):
            p = label[i][a]
            value = round((gram[p][p]+2*gram[0][p])*10**12)
            contributions.append(value*x[i][a])
            if witness[i] == a:
                score += value
            for j in range(i+1, sites):
                for b in range(1, levels):
                    q = label[j][b]
                    value = round(2*gram[p][q]*10**12)
                    if value == 0:
                        continue
                    z = model.new_bool_var("")
                    model.add_multiplication_equality(z, [x[i][a], x[j][b]])
                    contributions.append(z*value)
                    if witness[i] == a and witness[j] == b:
                        score += value
    assert score == row["cost"]
    model.add(sum(contributions) <= score-1)
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = 708
    solver.parameters.max_time_in_seconds = 8.0
    start = time.perf_counter_ns()
    verdict = solver.solve(model)
    elapsed = time.perf_counter_ns()-start
    assert verdict != cp_model.MODEL_INVALID
    info = dict(incumbent=score, result=solver.status_name(verdict), solve_ns=elapsed,
                branches=solver.num_branches, conflicts=solver.num_conflicts)
    if verdict in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        info["counterexample"] = [next(a for a, lit in enumerate(d) if solver.value(lit))
                                  for d in x]
    return info


def main(root, dest):
    dest.mkdir(exist_ok=True)
    records = {}
    for name in ("taesd3", "taef1", "taeqi2_1", "taesana"):
        source = json.loads((root / "2026-12-27-pbqp-sat/capture" / f"{name}.json").read_text())
        ref = json.loads((root / "2026-12-27-pbqp-groups/indexed" / f"{name}.json").read_text())
        records[name] = results = {}
        for levels in (2, 3):
            top = sum(source["weights"])*(levels-1)
            plans = ref[str(levels)]["plans"]
            results[levels] = {}
            for fraction in (1, 2, 3):
                budget = top*fraction//4
                outcome = decision(source, levels, budget, plans[str(budget)])
                print(name, levels, budget, outcome["result"], flush=True)
                results[levels][budget] = outcome
    (dest / "checks.json").write_text(json.dumps(records, indent=2)+"\n")
    (dest / "cpu.txt").write_text(subprocess.check_output(["lscpu"], text=True))
    assert not any("counterexample" in row for r in records.values()
                   for cases in r.values() for row in cases.values())


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
