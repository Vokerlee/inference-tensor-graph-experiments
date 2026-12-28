"""Replay a worker-local PBQP timetable and isolate continuation costs."""

import ctypes
from hashlib import sha256
import json
from pathlib import Path
import random
import sys
import time

import numpy as np

from pbqp_native_race import ordered
from pbqp_order_race import library, ROOT


def load_solver():
    solver = ctypes.CDLL(str(Path("continuation.so").resolve())).run_visits
    solver.argtypes = [ctypes.c_void_p]*6 + [ctypes.c_int]*3
    solver.restype = ctypes.c_int
    return solver


def program(lanes):
    forever = 400000000
    ids = list(dict.fromkeys(j for lane in lanes for j, _ in lane))
    tape = [(0, 0, forever)]
    for i, lane in enumerate(lanes, 1):
        for j, steps in lane:
            tape.append((i, ids.index(j)+1, steps))
    return ids, np.asarray(tape, dtype=np.int64)


def inputs(model, ids):
    source = ROOT/model/"sample.npz"
    record = json.loads((ROOT.parent/"races"/model/"race.json").read_bytes())
    assert record["sample"] == sha256(source.read_bytes()).hexdigest()
    assert library().tolist() == record["library"]
    with np.load(source, allow_pickle=False) as data:
        tables = np.ascontiguousarray(data["tables"])
        residual, target = data["blocks"], data["target"]
    batch, = record["records"]
    counts = np.asarray([batch["volume"]] + [batch["counts"][j] for j in ids])
    return tables, residual, target, counts.T, record["sample"]


def measure(solver, mode, tape, row, matrix, factors, expected, steps):
    count = len(steps)
    output = np.empty((count, 11), dtype=np.int64)
    metrics = np.empty(4, dtype=np.int64)
    args = row, factors, matrix, tape, output, metrics
    assert all(x.dtype == np.int64 and x.flags.c_contiguous for x in args)
    start = time.perf_counter_ns()
    error = solver(*(x.ctypes.data for x in args), count, len(tape), mode)
    native = time.perf_counter_ns() - start
    assert error == 0
    mode %= 10
    elapsed, winner, calls, size = metrics.tolist()
    assert 0 < elapsed <= native and 0 <= winner < count
    assert np.all(output[:, 0] <= steps)
    done = output[:, 0] == steps
    assert done[winner] and (mode == 5 or done.all())
    assert (output[done, 1:] == expected[None, 20:30]).all()
    if mode in (2, 3):
        assert calls == sum((int(x)+127)//128 for x in steps)
    return [elapsed, native, winner, calls, size, *output[:, 0].tolist()]


def trials(model, programs, modes, rounds, solver):
    rng = random.Random(127319)
    library_orders = library()
    setups = {}
    for key, (ids, tape) in programs.items():
        tables, residual, target, counts, _ = inputs(model, ids)
        assert len(tables) == 33
        spec = ("volume", *ids) if ids else "volume"
        indices, guide, k = ordered(tables, residual, spec, library_orders)
        assert k == 1+len(ids)
        setups[key] = tape, indices.reshape(33, k, 9), guide.reshape(33, k, -1), counts
    results = []
    for r in range(-2, rounds):
        rows = list(range(len(tables)))
        rng.shuffle(rows)
        trial = {}
        sequence = list(modes)
        rng.shuffle(sequence)
        for tag in sequence:
            mode, key = modes[tag]
            tape, orders, guides, counts = setups[key]
            records = [None]*len(tables)
            for i in rows:
                records[i] = measure(solver, mode, tape, tables[i], orders[i], guides[i],
                                     target[i], counts[i])
            trial[tag] = records
        if r >= 0:
            results.append(trial)
        print(model, r, {k: sum(row[0] for row in trial[k]) for k in trial}, flush=True)
    return results


def main(model):
    solver = load_solver()
    path = ROOT.parent/"races"/"schedules"/"ownership"/"owner-4.json"
    lanes = json.loads(path.read_bytes())["lanes"]
    baseline = json.loads((path.parents[1]/"ratios.json").read_bytes())["4"]["fixed"]
    assert len(lanes) == len(baseline) == 3
    single = {name: (i, "pinned") for i, name in enumerate(
        ("recursive", "stack", "sliced", "rotating"))}
    teams = {"volume": (4, "volume"), "fixed": (5, "fixed"), "pinned": (5, "pinned")}
    single.update({f"lazy_{name}": (mode+10, key)
                   for name, (mode, key) in single.items() if mode})
    teams.update({f"lazy_{name}": (mode+10, key)
                  for name, (mode, key) in teams.items()})
    groups = {"pinned": program(lanes),
              "fixed": program([[(j, 400000000)] for j in baseline]),
              "volume": program([])}
    report = dict(model=model, schedule=sha256(path.read_bytes()).hexdigest(),
                  sample=inputs(model, [])[4], ids={k: v[0] for k, v in groups.items()},
                  single=trials(model, groups, single, 11, solver),
                  teams=trials(model, groups, teams, 21, solver))
    Path(f"{model}.json").write_text(json.dumps(report, separators=(",", ":"))+"\n")


if __name__ == "__main__":
    main(sys.argv[1])
