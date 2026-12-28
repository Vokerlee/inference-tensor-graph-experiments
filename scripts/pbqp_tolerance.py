"""Prune a residual PBQP subtree when it cannot break a relative MSE guarantee.

Each run generates an exact export and reuses its inputs for every method.
The tolerance is per output filter, relative to the minimum shifted rounded
cost. The direct convolution check in pbqp_recombine.fit concerns the exact
path, not an export using approximate weights in all layers.
"""

from concurrent.futures import ThreadPoolExecutor
import ctypes
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter_ns
import sys

import numpy as np
import torch

from pbqp_decoder import CALIBRATION, HELD_OUT, inputs
from pbqp_direct import SelectCodes
from pbqp_discovery import Discovery, FULL, ROUNDS
from pbqp_order_writer import kernel, write
from pbqp_parallel_fits import route
from pbqp_preview import architecture
from pbqp_recombine import UNITS, evaluate, improve
from pbqp_volume import build, run


INVERSES = (0, 1000, 100, 20, 10)


def offset(base):
    scaled = np.rint(base*UNITS)
    assert np.isfinite(scaled).all() and np.abs(scaled).max() < 10**18
    return np.ascontiguousarray(scaled, dtype=np.int64)


class Tolerance(Discovery):
    def __init__(self):
        super().__init__()
        self.bound = ctypes.CDLL(str(Path("orders.so").resolve())).audit_tolerance
        self.bound.restype = ctypes.c_int
        self.bound.argtypes = [ctypes.c_void_p]*5 + [ctypes.c_int]*3

    def search(self, tables, guide, order, base, reciprocal):
        out = np.empty((len(base), 33), np.int64)
        args = tables, guide, order, offset(base), out
        assert all(x.dtype == np.int64 and x.flags.c_contiguous for x in args)
        if self.bound(*(a.ctypes.data for a in args), len(base), 4, reciprocal):
            raise ValueError("invalid bounded search")
        return out

    def __call__(self, codes, steps, gram, cross, tables, probe, *, base):
        data = (codes, steps, gram, cross, tables, "volume")
        guide, order = build(*data)
        exact = run(tables, guide, order, 4)
        pair = improve(tables, "pairs", 4, "orders.so")
        optimum = exact[:, 20]
        nominal = offset(base)
        reference = {"exact": exact, "pair": pair}
        entry = dict(digest=sha256(tables).hexdigest(), offset=nominal.tolist(),
                     optimum=optimum.tolist(), nodes=exact[:, 30].tolist(),
                     pair=pair[:, 20].tolist(), tests={})
        for reciprocal in INVERSES:
            selected = self.search(tables, guide, order, base, reciprocal)
            value = selected[:, 20]
            np.testing.assert_array_equal(evaluate(tables, selected[:, 21:30]), value)
            assert np.all((selected[:, 31] <= optimum) & (optimum <= value)
                          & (value <= pair[:, 20]))
            if reciprocal == 0:
                np.testing.assert_array_equal(value, optimum)
                np.testing.assert_array_equal(selected, self.invoke(tables, guide, order, FULL, True))
            else:
                for a, b, d in zip(value.tolist(), optimum.tolist(), nominal.tolist(), strict=True):
                    assert reciprocal*(a-b) <= max(0, d+b)
            method = f"r{reciprocal}"
            reference[method] = selected
            entry["tests"][method] = dict(work=selected[:, 30].tolist(),
                                           loss=(value-optimum).tolist(),
                                           last=selected[:, 32].tolist())
        timings = []
        methods = list(reference)
        for iteration in range(ROUNDS+2):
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
                        selected = self.search(tables, new, perm, base, int(method[1:]))
                trial[method] = perf_counter_ns()-start
                np.testing.assert_array_equal(selected, reference[method])
            if iteration >= 2:
                timings.append(trial)
        entry["timings"] = timings
        self.rows.append(entry)
        self.timers.append((0, 0))
        self.assignment.update(exact[:, :30].tobytes())
        print("layer", len(self.rows), *(entry["tests"][k]["work"][probe]
                                         for k in ("r0", "r100", "r10")), flush=True)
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
            plan = Tolerance()
            fit = partial(route("orders", direct, pool), include_base=True)
            trial = write("current", net, arch, z, dest, name, verify=True, fit_method=fit, plan=plan)
            assert len(plan.rows) == 33
            report = dict(name=name, images=photos.split(), assignments=trial["assignments"],
                          file=trial["hash"], layers=plan.rows)
            (dest/f"fit-{index}.json").write_text(json.dumps(report, separators=(",", ":"))+"\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
