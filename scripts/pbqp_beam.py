"""Audit coordinate beam search on exactly the integer costs used by the exporter."""

from concurrent.futures import ThreadPoolExecutor
import ctypes
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import sys
from time import perf_counter_ns
from statistics import median

import numpy as np
import torch

from pbqp_decoder import HELD_OUT, inputs
from pbqp_direct import SelectCodes
from pbqp_order_writer import write
from pbqp_parallel_fits import route
from pbqp_preview import architecture
from pbqp_recombine import evaluate
from pbqp_volume import build, run


WIDTHS = (1, 4, 16, 64, 256)
TIMED = (0, 4, 16, 64)
ROUNDS = 12


def check_one(table, order, initial, width, answer):
    """Independent repricing, no incremental fields or partial selection."""
    beam = np.array([initial])
    for sweep in range(1, 65):
        previous = beam
        for i in order:
            candidates = np.repeat(beam, 9, axis=0)
            candidates[:, i] = np.arange(len(candidates)) % 9
            unique = np.unique(candidates, axis=0)
            cost = evaluate(table[None], unique)
            chosen = np.argsort(cost, kind="stable")[:width]
            beam = unique[chosen]
        if sweep == 1:
            assert answer[0] == cost[chosen[0]]
        if np.array_equal(beam, previous):
            assert answer[1] == cost[chosen[0]] and answer[2] == sweep
            np.testing.assert_array_equal(answer[3:], beam[0])
            return
    raise AssertionError("beam did not converge")


class Comparison:
    def __init__(self):
        self.solve = ctypes.CDLL(str(Path("beam.so").resolve())).beam_solve
        self.solve.restype = ctypes.c_int
        self.solve.argtypes = [ctypes.c_void_p]*4 + [ctypes.c_int]
        self.rows = []
        self.random = Random(1977)
        self.tables = sha256()
        self.assignment = sha256()
        self.timers = []

    def compare(self, tables, order, exact, multi=False):
        initial = np.ascontiguousarray(exact[:, 11:20])
        np.testing.assert_array_equal(evaluate(tables, initial), exact[:, 10])
        assert (np.sort(order, axis=1) == np.arange(9)).all()
        output = np.empty((64, 14), dtype=np.int64)
        args = tables, order, initial, output
        assert all(x.dtype == np.int64 and x.flags.c_contiguous for x in args)
        result = {}
        for width in WIDTHS:
            ptrs = [x.ctypes.data for x in args]
            if multi:
                ptrs[2] = None
            if self.solve(*ptrs, width):
                raise ValueError("no fixed point in 64 sweeps")
            assert np.all(exact[:, 10] >= output[:, 12])
            assert np.all(output[:, 12] >= output[:, 0])
            assert np.all(output[:, 0] >= output[:, 1])
            assert np.all(output[:, 1] >= exact[:, 20])
            np.testing.assert_array_equal(evaluate(tables, output[:, 3:12]), output[:, 1])
            if not self.rows and not multi:
                check_one(tables[0], order[0], initial[0], width, output[0, :12])
            if multi and width == 1:
                gap = output[:, 12]-exact[:, 20]
                result["seed"] = {int(i): int(gap[i]) for i in np.flatnonzero(gap)}
            first, final = (output[:, :2]-exact[:, 20, None]).T
            result[width] = dict(
                first={int(i): int(first[i]) for i in np.flatnonzero(first)},
                final={int(i): int(final[i]) for i in np.flatnonzero(final)},
                sweeps=output[:, 2].tolist(),
            )
        return result

    def benchmark(self, data, tables, physical, exact, quality):
        # The physical order is fixed. Exact includes volume ordering,
        # factorization, rounding, integer correction and all search.
        sample = np.empty((64, 14), dtype=np.int64)
        measurements = []
        for iteration in range(ROUNDS + 2):
            times = {}
            for width in self.random.sample(TIMED, len(TIMED)):
                if width:
                    args = tables.ctypes.data, physical.ctypes.data, None, sample.ctypes.data, width
                    begin = perf_counter_ns()
                    failed = self.solve(*args)
                    times[width] = perf_counter_ns()-begin
                    assert not failed
                    gap = sample[:, 1]-exact[:, 20]
                    observed = {int(i): int(gap[i]) for i in np.flatnonzero(gap)}
                    assert observed == quality[width]["final"]
                else:
                    begin = perf_counter_ns()
                    guide, order = build(*data, tables, "volume")
                    result = run(tables, guide, order, 4)
                    times[width] = perf_counter_ns()-begin
                    np.testing.assert_array_equal(result[:, :30], exact[:, :30])
            if iteration >= 2:
                measurements.append(times)
        return measurements

    def __call__(self, codes, steps, gram, cross, tables, probe):
        self.tables.update(tables)
        begin = perf_counter_ns()
        guide, volume = build(codes, steps, gram, cross, tables, "volume")
        ready = perf_counter_ns()
        exact = run(tables, guide, volume, 4)
        self.timers.append((ready-begin, perf_counter_ns()-ready))
        self.assignment.update(exact[:, :30].tobytes())
        np.testing.assert_array_equal(evaluate(tables, exact[:, 21:30]), exact[:, 20])
        physical = np.tile(np.arange(9, dtype=np.int64), (64, 1))
        multi = self.compare(tables, physical, exact, True)
        timings = self.benchmark((codes, steps, gram, cross), tables, physical, exact, multi)
        self.rows.append(dict(multi=multi, timings=timings,
                              reordered=self.compare(tables, volume, exact, True),
                              table=sha256(tables).hexdigest(),
                              optimum=exact[:, 20].tolist(),
                              initial=exact[:, 10].tolist(),
                              physical=self.compare(tables, physical, exact),
                              volume=self.compare(tables, volume, exact)))
        print("layer", len(self.rows), flush=True)
        return exact


@torch.inference_mode()
def main(models, dest, name):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    dest.mkdir()
    arch = architecture(models, name)
    direct = {1: SelectCodes("libquartet.so", method="ball", threads=1)}
    plan = Comparison()
    names = " ".join(HELD_OUT.split()[:8])
    net = arch.TAESD(str(models/f"{name}_encoder.pth"), str(models/f"{name}_decoder.pth")).eval()
    z = net.encoder(inputs(models, names))
    with ThreadPoolExecutor(max_workers=4, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        trial = write("current", net, arch, z, dest, name, verify=True,
                      fit_method=route("orders", direct, pool), plan=plan)
    assert len(plan.rows) == 33
    report = dict(name=name, tables=plan.tables.hexdigest(), file=trial["hash"],
                  images={f: sha256((models/f).read_bytes()).hexdigest() for f in names.split()},
                  layers=plan.rows)
    for key in TIMED:
        totals = [sum(x["timings"][r][key] for x in plan.rows) for r in range(ROUNDS)]
        print("stage", key, median(totals))
    for rule in ("physical", "volume", "multi", "reordered"):
        for width in WIDTHS:
            print(rule, width, *(sum(len(x[rule][width][stage]) for x in plan.rows)
                                 for stage in ("first", "final")))
    (dest/"beam.json").write_text(json.dumps(report, separators=(",", ":"))+"\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
