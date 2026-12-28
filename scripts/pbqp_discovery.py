"""Measure the effort spent finding the optimum and proving it.

Each decision starts with the best of nine pair descents. The fixed
prefix limit includes the root. The full search used as a control keeps
its native initial incumbent, label ties and permutation. No assignment
from the control is visible during limited search.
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


LIMIT = 4096
FULL = 50000000  # more than (9**9-1)/8
ROUNDS = 12


class Discovery:
    def __init__(self):
        self.audit = ctypes.CDLL(str(Path("orders.so").resolve())).audit_limit
        self.audit.restype = ctypes.c_int
        self.audit.argtypes = [ctypes.c_void_p]*4 + [ctypes.c_int]*4
        self.timers = []
        self.assignment = sha256()
        self.rows = []
        self.rng = Random(1977)

    def invoke(self, tables, guide, order, limit, sort):
        out = np.empty((64, 33), np.int64)
        args = tables, guide, order, out
        assert all(x.dtype == np.int64 and x.flags.c_contiguous for x in args)
        if self.audit(*(x.ctypes.data for x in args), 64, 4, limit, int(sort)):
            raise ValueError("invalid bounded search")
        return out

    def __call__(self, codes, steps, gram, cross, tables, probe):
        data = (codes, steps, gram, cross, tables, "volume")
        guide, order = build(*data)
        exact = run(tables, guide, order, 4)
        pair = improve(tables, "pairs", 4, "orders.so")
        optimum = exact[:, 20]
        reference = {"exact": exact, "pair": pair}
        entry = dict(digest=sha256(tables).hexdigest(),
                     optimum=optimum.tolist(), nodes=exact[:, 30].tolist(),
                     pair=pair[:, 20].tolist(), tests={})
        for rule, sorted_children in (("ordered", True), ("plain", False)):
            variants = {}
            full = self.invoke(tables, guide, order, FULL, sorted_children)
            np.testing.assert_array_equal(full[:, 20], optimum)
            np.testing.assert_array_equal(full[:, 31], optimum)
            previous = pair[:, 20]
            for quota in (256, 1024, LIMIT, 16384, FULL):
                trial = full if quota == FULL else self.invoke(
                    tables, guide, order, quota, sorted_children)
                cost, nodes, lower, last = trial[:, 20], trial[:, 30], trial[:, 31], trial[:, 32]
                np.testing.assert_array_equal(evaluate(tables, trial[:, 21:30]), cost)
                assert np.all((lower <= optimum) & (optimum <= cost) & (cost <= previous))
                np.testing.assert_array_equal(nodes, np.minimum(full[:, 30], quota))
                np.testing.assert_array_equal(cost == optimum, full[:, 32] <= quota)
                assert np.all((last <= nodes) & ((nodes == quota) | (lower == cost)))
                if quota == LIMIT:
                    reference[rule] = trial
                if quota == FULL:
                    reference[rule+"_full"] = trial
                variants[quota] = dict(nodes=nodes.tolist(), found=last.tolist(),
                                       gap=(cost-optimum).tolist(), uncertainty=(cost-lower).tolist())
                previous = cost
            entry["tests"][rule] = variants
        timings = []
        for iteration in range(ROUNDS+2):
            methods = list(reference)
            self.rng.shuffle(methods)
            trial = {}
            for method in methods:
                start = perf_counter_ns()
                if method == "pair":
                    selected = np.empty_like(pair)
                    if kernel()(tables.ctypes.data, selected.ctypes.data, 64, 5, 4):
                        raise ValueError("pair solver failed")
                else:
                    new, perm = build(*data)
                    if method == "exact":
                        selected = run(tables, new, perm, 4)
                    else:
                        quota = FULL if method.endswith("_full") else LIMIT
                        selected = self.invoke(tables, new, perm, quota, method.startswith("ordered"))
                trial[method] = perf_counter_ns()-start
                np.testing.assert_array_equal(selected, reference[method])
            if iteration >= 2:
                timings.append(trial)
        entry["timings"] = timings
        self.rows.append(entry)
        self.timers.append((0, 0))
        self.assignment.update(exact[:, :30].tobytes())
        print("layer", len(self.rows), int((pair[:, 20] > optimum).sum()), flush=True)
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
            plan = Discovery()
            trial = write("current", net, arch, z, dest, name, verify=True,
                          fit_method=route("orders", direct, pool), plan=plan)
            assert len(plan.rows) == 33
            report = dict(name=name, images=photos.split(), assignments=trial["assignments"],
                          file=trial["hash"], layers=plan.rows)
            (dest/f"fit-{index}.json").write_text(json.dumps(report, separators=(",", ":"))+"\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
