"""Cross-check a three-block lower bound on archived nine-way PBQP rows."""

import ctypes
import json
from pathlib import Path
import sys
import time

import numpy as np
from ortools.sat.python import cp_model


METHODS = ("project", "balance", "split", "centered")
EDGES = list(zip(*np.triu_indices(9, 1)))


def rescore(tables, x):
    unary = tables[:, :81].reshape(-1, 9, 9)
    edges = tables[:, 81:].reshape(-1, 36, 9, 9)
    rows = np.arange(len(tables))
    total = sum(unary[rows, i, x[:, i]] for i in range(9))
    return total+sum(edges[rows, t, x[:, i], x[:, j]] for t, (i, j) in enumerate(EDGES))


def independent(table, target):
    """Cold solver on the first, middle and last archived exact-trajectory row."""
    model = cp_model.CpModel()
    x = [[model.new_bool_var("") for _ in range(9)] for _ in range(9)]
    terms = [v for site in x for v in site]
    for site in x:
        model.add_exactly_one(site)
    for i, j in EDGES:
        y = [[model.new_bool_var("") for _ in range(9)] for _ in range(9)]
        for a in range(9):
            model.add(sum(y[a]) == x[i][a])
            model.add(sum(row[a] for row in y) == x[j][a])
            terms.extend(y[a])
    model.minimize(sum(int(w)*var for w, var in zip(table, terms, strict=True)))
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.max_time_in_seconds = 5
    status = solver.solve(model)
    if status in (cp_model.INFEASIBLE, cp_model.MODEL_INVALID):
        raise AssertionError(solver.status_name(status))
    found = None
    if status in (cp_model.FEASIBLE, cp_model.OPTIMAL):
        x = np.array([[next(i for i, v in enumerate(row) if solver.value(v)) for row in x]])
        found = int(rescore(table[None], x)[0])
        assert found >= target
        if status == cp_model.OPTIMAL:
            assert found == target
    return dict(result=solver.status_name(status), seconds=solver.wall_time,
                optimum=int(target), feasible=found, bound=solver.best_objective_bound)


def run(archive, dest):
    dest.mkdir(exist_ok=True)
    lib = ctypes.CDLL(str(Path("orders.so").resolve())).replay_orders
    lib.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.restype = ctypes.c_int
    with np.load(archive, allow_pickle=False) as data:
        raw = np.vstack([data[name] for name in ("intact", "descent", "exact")])
    assert raw.shape == (99, 3028) and raw.dtype == np.int64
    tables = np.ascontiguousarray(raw[:, :2997])
    expected = raw[:, 2997:3027]
    buffer = np.empty((len(raw), 31), np.int64)
    tasks = [(method, 4) for method in METHODS]+[("centered", 1)]
    times, counts = {}, {}
    rng = np.random.default_rng(9177)
    for iteration in range(8):
        for index in rng.permutation(len(tasks)):
            name, threads = tasks[index]
            tag = f"{name}-{threads}"
            start = time.perf_counter_ns()
            code = lib(tables.ctypes.data, buffer.ctypes.data, len(tables),
                       METHODS.index(name), threads)
            elapsed = time.perf_counter_ns()-start
            if code:
                raise RuntimeError(f"replay {tag} returned {code} at {np.abs(tables).max()}")
            np.testing.assert_array_equal(buffer[:, :30], expected)
            np.testing.assert_array_equal(rescore(tables, buffer[:, 21:30]), expected[:, 20])
            if iteration:
                times.setdefault(tag, []).append(elapsed)
            else:
                counts[tag] = buffer[:, 30].tolist()
                print(tag, elapsed/1e6, sum(counts[tag]), flush=True)
    reference = {str(i):independent(tables[i+66], expected[i+66, 20]) for i in (0, 16, 32)}
    result = dict(times_ns=times, counters=counts, reference=reference)
    (dest/"replay.json").write_text(json.dumps(result, allow_nan=False)+"\n")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:3]))
