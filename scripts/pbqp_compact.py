"""Compile a compact PBQP payload, solve on the consuming worker, export and reload.

Audit runs are outside all timing intervals. Each method generates its own
calibration activations. Comparisons with an exact oracle therefore use
the tables observed on that method's path, including after earlier changes.
"""

from concurrent.futures import ThreadPoolExecutor
import ctypes
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import sys
from time import perf_counter_ns

import numpy as np
import torch

from pbqp_decoder import CALIBRATION, HELD_OUT, inputs
from pbqp_direct import SelectCodes
from pbqp_order_writer import kernel, write
from pbqp_packet import load_packet
from pbqp_parallel_fits import route
from pbqp_preview import architecture
from pbqp_recombine import ROWS, UNITS, evaluate
from pbqp_tolerance import offset
from pbqp_volume import build, run


METHODS = ("original", "pair", "compact1", "compact4", "bounded", "onepercent")
TRIANGLE = np.triu_indices(8)


def within(codes, steps, gram):
    """Integer upper triangles. No cross-tap products are recomputed."""
    values = codes*steps.double().numpy().reshape(ROWS, 9, 1, 1)
    delta = values[:, :, 1:]-values[:, :, :1]
    h = gram.reshape(9, 64, 9, 64)
    blocks = np.empty((ROWS, 9, 36), dtype=np.float64)
    for i in range(9):
        x = delta[:, i]
        matrix = (x@h[i, :, i, :])@x.swapaxes(1, 2)
        blocks[:, i] = matrix[:, *TRIANGLE]
    scaled = np.rint(blocks*(2*UNITS))
    assert np.abs(scaled).max() < 2**52
    return np.ascontiguousarray(scaled, dtype=np.int64)


class Export:
    def __init__(self, mode, audit):
        self.mode = mode
        self.audit = audit
        self.verify = []
        self.assignment = sha256()
        self.timers = []
        self.solve = ctypes.CDLL(str(Path("orders.so").resolve())).solve_compact
        self.solve.argtypes = [ctypes.c_void_p]*5 + [ctypes.c_int]*3
        self.solve.restype = ctypes.c_int

    def __call__(self, codes, steps, gram, cross, tables, probe, *, base):
        start = perf_counter_ns()
        order = None
        lower = None
        args = codes, steps, gram, cross, tables, "volume"
        if self.mode == "original":
            guide, order = build(*args)
            prepared = perf_counter_ns()
            result = run(tables, guide, order, 4)
        elif self.mode == "pair":
            prepared = start
            result = np.empty((ROWS, 31), np.int64)
            if kernel()(tables.ctypes.data, result.ctypes.data, ROWS, 5, 4):
                raise ValueError("pair descent failed")
        else:
            blocks = within(codes, steps, gram)
            nominal = offset(base)
            prepared = perf_counter_ns()
            order = np.empty((ROWS, 9), np.int64)
            out = np.empty((ROWS, 33), np.int64)
            fields = tables, blocks, nominal, order, out
            assert tables.shape == (ROWS, 2997) and nominal.shape == (ROWS,)
            assert all(x.dtype == np.int64 and x.flags.c_contiguous for x in fields)
            workers = 1 if self.mode == "compact1" else 4
            r = {"bounded": 0, "onepercent": 100}.get(self.mode, -1)
            if self.solve(*(x.ctypes.data for x in fields), ROWS, workers, r):
                raise ValueError("compact factor refused a graph")
            lower = out[:, 31]
            result = out[:, :31]
        done = perf_counter_ns()
        self.timers.append((prepared-start, done-prepared))
        self.assignment.update(result[:, :30].tobytes())
        if self.audit:
            old, indices = build(*args)
            ref = run(tables, old, indices, 4)
            best = ref[:, 20]
            value = result[:, 20]
            np.testing.assert_array_equal(evaluate(tables, result[:, 21:30]), value)
            assert np.all(best <= value)
            if lower is not None:
                assert np.all(lower <= best)
            if self.mode.startswith("compact"):
                np.testing.assert_array_equal(result[:, :30], ref[:, :30])
            if self.mode == "bounded":
                np.testing.assert_array_equal(value, best)
            nominal = offset(base)
            if self.mode == "onepercent":
                for d, lo, hi in zip(nominal.tolist(), lower.tolist(), value.tolist(), strict=True):
                    assert 100*(hi-lo) <= max(0, d+lo)
            self.verify.append(dict(
                digest=sha256(tables).hexdigest(),
                offset=nominal.tolist(), optimum=best.tolist(), cost=value.tolist(),
                lower=None if lower is None else lower.tolist(),
                order_changes=None if order is None else int((order != indices).any(1).sum()),
                nodes=result[:, 30].tolist(),
            ))
        return result


def compare(phases):
    for method in METHODS:
        print(method, flush=True)
        for key in ("allocation", "total"):
            values = np.array([row[method][key] for row in phases])
            ref = np.array([row["original"][key] for row in phases])
            print(key, round(np.median(values)/1e6, 2), round(np.median(ref/values), 4),
                  int((ref > values).sum()), flush=True)


@torch.inference_mode()
def main(models, dest, name, cohort):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    dest.mkdir()
    arch = architecture(models, name)
    net = arch.TAESD(str(models/f"{name}_encoder.pth"), str(models/f"{name}_decoder.pth")).eval()
    direct = {1: SelectCodes("libquartet.so", method="ball", threads=1)}
    sets = [CALIBRATION, " ".join(HELD_OUT.split()[:8])]
    with ThreadPoolExecutor(max_workers=4, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        fit = partial(route("orders", direct, pool), include_base=True)
        index = cohort
        photos = sets[index]
        z = net.encoder(inputs(models, photos))
        hold = net.encoder(inputs(models, sets[1-index]))
        expected = net.decoder(hold)
        records = {}
        for mode in METHODS:
            plan = Export(mode, True)
            check = write(mode, net, arch, z, dest, name, verify=True, fit_method=fit, plan=plan)
            output = load_packet(dest/(mode+".bin"), arch, name)(hold)
            mse = (output.double()-expected.double()).square().mean((1, 2, 3))
            records[mode] = dict(file=check["hash"], assignments=check["assignments"],
                                 mse=mse.tolist(), layers=plan.verify)
            print("audit", index, mode, check["hash"][:12], float(mse.mean()), flush=True)
        for mode in ("compact1", "compact4"):
            for key in ("file", "assignments", "mse"):
                assert records[mode][key] == records["original"][key]
        rng = Random(729+index)
        trials = []
        for repetition in range(13):
            order = list(METHODS)
            rng.shuffle(order)
            trial = {}
            for mode in order:
                plan = Export(mode, False)
                result = write(mode, net, arch, z, dest, name, fit_method=fit, plan=plan)
                assert result["hash"] == records[mode]["file"]
                assert result["assignments"] == records[mode]["assignments"]
                trial[mode] = result
            if repetition:
                trials.append(trial)
            print("complete", index, repetition, flush=True)
        compare(trials)
        data = dict(name=name, train=photos.split(), test=sets[1-index].split(),
                    records=records, trials=trials)
        (dest/f"export-{index}.json").write_text(json.dumps(data, separators=(",", ":"))+"\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]))
