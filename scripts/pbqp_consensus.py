"""Audit an agreement rule without using exact costs to choose its threshold.

The exact assignments set the subsequent inputs. Each timed algorithm
receives identical prices and data. Local fits bypass guide construction.
The selective method deliberately constructs the guide for every row.
"""

from concurrent.futures import ThreadPoolExecutor
import ctypes
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import perf_counter_ns
import sys

import numpy as np
import torch

from pbqp_decoder import CALIBRATION, HELD_OUT, inputs
from pbqp_direct import SelectCodes
from pbqp_order_writer import kernel, write
from pbqp_parallel_fits import route
from pbqp_preview import architecture
from pbqp_recombine import evaluate, improve
from pbqp_volume import build, run


METHODS = ("pairs", "selective", "exact")
REPEATS = 12


class Agreement:
    def __init__(self):
        self.audit = ctypes.CDLL(str(Path("orders.so").resolve())).audit_starts
        self.audit.restype = ctypes.c_int
        self.audit.argtypes = [ctypes.c_void_p]*5 + [ctypes.c_int]*3
        self.timers = []
        self.assignment = sha256()
        self.rows = []
        self.rng = Random(1974)

    def invoke(self, tables, guide, order, record=None):
        out = np.empty((64, 31), np.int64)
        args = tables, guide, order, out
        assert all(x.dtype == np.int64 and x.flags.c_contiguous for x in args)
        ptr = None if record is None else record.ctypes.data
        status = self.audit(*(x.ctypes.data for x in args), ptr, 64, 4, int(record is None))
        if status:
            raise ValueError("invalid input to the selection rule")
        return out

    def __call__(self, codes, steps, gram, cross, tables, probe):
        data = (codes, steps, gram, cross, tables, "volume")
        guide, order = build(*data)
        exact = run(tables, guide, order, 4)
        fits = np.empty((64, 9, 10), np.int64)
        pairs = self.invoke(tables, guide, order, fits)
        local = improve(tables, "pairs", 4, "orders.so")
        np.testing.assert_array_equal(pairs[:, :30], local[:, :30])
        for a in range(9):
            np.testing.assert_array_equal(evaluate(tables, fits[:, a, 1:]), fits[:, a, 0])
        np.testing.assert_array_equal(evaluate(tables, exact[:, 21:30]), exact[:, 20])
        hits = fits[:, :, 0] == pairs[:, 20, None]
        assert hits.any(axis=1).all() and (exact[:, 20] <= pairs[:, 20]).all()
        common = hits.all(axis=1)
        reference = {"pairs": pairs, "exact": exact,
                     "selective": np.where(common[:, None], pairs, exact)}
        costs = []
        for iteration in range(2+REPEATS):
            methods = list(METHODS)
            self.rng.shuffle(methods)
            trial = {}
            for method in methods:
                start = perf_counter_ns()
                if method == "pairs":
                    selected = np.empty_like(pairs)
                    if kernel()(tables.ctypes.data, selected.ctypes.data, 64, 5, 4):
                        raise ValueError("pair solver failed")
                else:
                    new, perm = build(*data)
                    if method == "exact":
                        selected = run(tables, new, perm, 4)
                    else:
                        selected = self.invoke(tables, new, perm)
                trial[method] = perf_counter_ns()-start
                np.testing.assert_array_equal(selected[:, :30], reference[method][:, :30])
            if iteration >= 2:
                costs.append(trial)
        # Compare actual coefficient vectors as proposal labels may coincide.
        coefficients = codes[np.arange(64)[:, None, None], np.arange(9)[None, None, :],
                             fits[:, :, 1:]]
        same = (coefficients == coefficients[:, :1]).all(axis=(1, 2, 3))
        assert np.all(~same | common)
        row = dict(digest=sha256(tables).hexdigest(), fits=fits[:, :, 0].tolist(),
                   identical=same.tolist(), optimal=exact[:, 20].tolist(),
                   intact=exact[:, 0].tolist(), expansions=exact[:, 30].tolist(),
                   timings=costs)
        self.rows.append(row)
        self.timers.append((0, 0))
        self.assignment.update(exact[:, :30].tobytes())
        print("layer", len(self.rows), int(common.sum()), int((pairs[:, 20] > exact[:, 20]).sum()),
              flush=True)
        return exact


@torch.inference_mode()
def main(models, dest, name):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    dest.mkdir()
    arch = architecture(models, name)
    direct = {1: SelectCodes("libquartet.so", method="ball", threads=1)}
    with ThreadPoolExecutor(max_workers=4, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        for index, photos in enumerate((CALIBRATION, " ".join(HELD_OUT.split()[:8]))):
            net = arch.TAESD(str(models/f"{name}_encoder.pth"), str(models/f"{name}_decoder.pth")).eval()
            z = net.encoder(inputs(models, photos))
            plan = Agreement()
            trial = write("current", net, arch, z, dest, name, verify=True,
                          fit_method=route("orders", direct, pool), plan=plan)
            assert len(plan.rows) == 33
            report = dict(name=name, images=photos.split(), assignments=trial["assignments"],
                          file=trial["hash"], layers=plan.rows)
            (dest/f"fit-{index}.json").write_text(json.dumps(report, separators=(",", ":"))+"\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
