"""Cross-check small binary components under a layer-wide bit budget."""

import hashlib
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from ortools.sat.python import cp_model


BITS = np.array(list(product((0, 1), repeat=9)), dtype=np.int64)
I, J = np.triu_indices(9, 1)
FEATURES = np.column_stack((BITS, BITS[:, I]*BITS[:, J]))
COUNT = BITS.sum(1)
UNIT = 10**12
BUDGET = 92


def reference(cost):
    """Enumerate all coefficients per row, retaining exact counts including losses."""
    scores = cost@FEATURES.T
    table = np.stack([scores[:, COUNT == k].min(axis=1) for k in range(10)], axis=1)
    dp = np.full(BUDGET+1, 2**61, np.int64)
    dp[0] = 0
    for row in table[::-1]:
        step = dp.copy()
        for k in range(1, 10):
            step[k:] = np.minimum(step[k:], dp[:-k]+row[k])
        dp = step
    return table, int(dp.min())


def external(table, optimal):
    """Give CP-SAT the same row decomposition for free, excluding row setup time."""
    start = time.perf_counter_ns()
    model = cp_model.CpModel()
    costs = []
    counts = []
    for row in table:
        # Exactly one row option. Higher counts without a strict saving
        # are dominated for an upper-bound query.
        keep = [0]+[k for k in range(1, 10) if row[k] < row[:k].min()]
        flags = [model.new_bool_var("") for _ in keep]
        model.add_exactly_one(flags)
        costs.extend(int(row[k])*x for k,x in zip(keep,flags))
        counts.extend(k*x for k,x in zip(keep,flags))
    model.add(sum(counts) <= BUDGET)
    model.minimize(sum(costs))
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.max_time_in_seconds = 2.
    solver.parameters.random_seed = 522
    solver.parameters.absolute_gap_limit = 0.
    solver.parameters.relative_gap_limit = 0.
    begin = time.perf_counter_ns()
    status = solver.solve(model)
    result = dict(status=solver.status_name(status), build_ns=begin-start,
                  solve_ns=time.perf_counter_ns()-begin)
    assert status in (cp_model.OPTIMAL, cp_model.FEASIBLE, cp_model.UNKNOWN)
    if status != cp_model.UNKNOWN:
        value = solver.value(sum(costs))
        assert value >= optimal
        if status == cp_model.OPTIMAL:
            assert value == optimal
        result.update(cost=int(value))
    return result


def score(cost, bits):
    terms = np.column_stack((bits, bits[:, I]*bits[:, J]))
    return (cost*terms).sum().item()


def verify(values, cost, response):
    optimum, visited, coupled, *masks = response
    bits = (np.array(masks)[:, None] >> np.arange(9)) & 1
    assert bits.shape == (64, 9) and bits.sum() <= BUDGET
    assert score(cost, bits) == optimum
    profile, checked = reference(cost)
    assert checked == optimum
    original = values[:, 45:].astype(int)
    delta = score(values[:, :45], bits)-score(values[:, :45], original)
    assert abs(delta) <= 2880/UNIT+1e-10
    # Compare exact one-row minima with the independent capacity test.
    used = int(profile.argmin(axis=1).sum())
    assert coupled == (used > BUDGET)
    return dict(cost=optimum, selected=masks, nodes=visited, unconstrained=used,
                coupled=bool(coupled), changed=int((bits != original).sum()),
                discrepancy=delta, external=external(profile, optimum))


def main(source, dest):
    dest.mkdir(exist_ok=True)
    data = np.load(source/"objectives.npz", allow_pickle=False)["rows"]
    archive = json.loads((source/"order.json").read_text())
    digest = hashlib.sha256(data.tobytes()).hexdigest()
    assert data.shape == (33, 64, 54) and digest == archive["objective_hash"]
    cost = np.rint(data[:, :, :45]*UNIT).astype(np.int64)
    assert np.abs(cost).max() < 10**15
    raw = "\n".join(" ".join(map(str,row)) for row in cost.reshape(-1, 45))
    log = subprocess.check_output(["./plan"], input=raw, text=True, timeout=100)
    plans = []
    timings = {}
    for line in log.splitlines():
        tag, *items = line.split()
        if tag == "plan":
            idx, *values = map(int, items)
            assert idx == len(plans)
            plans.append(verify(data[idx], cost[idx], values))
        else:
            assert tag == "ns"
            index, screen, full, workers, ns = map(int, items)
            label = ("screen" if screen else "scan")+("_always" if full else "_check")+str(workers)
            series = timings.setdefault(label, [])
            assert len(series) == index
            series.append(ns)
    assert len(plans) == 33 and len(timings) == 6 and all(len(v)==31 for v in timings.values())
    output = dict(input_sha256=digest, unit=UNIT, timings=timings, plans=plans)
    (dest/"solver.json").write_text(json.dumps(output, allow_nan=False)+"\n")


if __name__ == "__main__":
    main(*map(Path,sys.argv[1:]))
