"""Time complete quantized decoder export while changing only the tap search."""

import ctypes
from functools import lru_cache, partial
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from pbqp_decoder import CALIBRATION, inputs
from pbqp_packet import load_packet, write_packet
from pbqp_packet_eval import calibrate
from pbqp_preview import architecture
from pbqp_recombine import ROWS, fit
from pbqp_squares import embed, guided


METHODS = ("project", "split", "guided1", "guided4", "descent")


@lru_cache(maxsize=1)
def kernel():
    method = ctypes.CDLL(str(Path("orders.so").resolve())).replay_orders
    method.restype = ctypes.c_int
    method.argtypes = [ctypes.c_void_p]*2+[ctypes.c_int]*3
    return method


class Planner:
    def __init__(self, mode):
        if mode not in (*METHODS, "pairs", "reduced"):
            raise ValueError(f"unknown search {mode}")
        self.mode = mode
        self.timers = []
        self.assignment = hashlib.sha256()

    def __call__(self, codes, steps, gram, cross, tables, probe):
        start = time.perf_counter_ns()
        if self.mode.startswith("guided"):
            guide = embed(codes, steps, gram, cross, tables)
            prepared = time.perf_counter_ns()
            result = guided(tables, guide, int(self.mode[-1]))
        else:
            prepared = start
            result = np.empty((ROWS, 31), np.int64)
            method = {"project":0, "split":2, "descent":4, "pairs":5, "reduced":6}[self.mode]
            error = kernel()(tables.ctypes.data, result.ctypes.data, ROWS, method, 4)
            if error:
                raise RuntimeError(f"table search returned {error}")
        end = time.perf_counter_ns()
        self.assignment.update(result[:, :30].tobytes())
        self.timers.append((prepared-start, end-prepared))
        if self.mode == "descent":
            assert (result[:, 30] == 0).all()
            assert np.array_equal(result[:, 10:20], result[:, 20:30])
        return result


def write(mode, net, arch, z, dest, name, *, verify=False, fit_method=fit, plan=None):
    """Include scale selection, candidate creation, binding and file writing."""
    if plan is None:
        plan = Planner(mode)
    path = dest/(mode+".bin")
    selector = partial(fit_method, "descent" if mode == "descent" else "exact",
                       probes=[], planner=plan, audit=verify)
    start = time.perf_counter_ns()
    data, rows, expected = calibrate(net, z, arch.Block, "ball", 1, selector)
    write_packet(path, name, "ball", net.decoder, arch.Block, data)
    total = time.perf_counter_ns()-start
    assert path.stat().st_size == 524108 and len(plan.timers) == 33
    assert torch.equal(load_packet(path, arch, name)(z), expected)
    prep, search = np.array(plan.timers).sum(0)
    return dict(total=total, setup=int(prep), solve=int(search), allocation=int(prep+search),
                proposals=sum(row["proposals_ns"] for row in rows),
                tables=sum(row["tables_ns"] for row in rows),
                hash=hashlib.sha256(path.read_bytes()).hexdigest(),
                assignments=plan.assignment.hexdigest())


def summarize(trials, methods=METHODS):
    times = {key:np.array([[r[m][key] for m in methods] for r in trials])
             for key in ("total", "setup", "solve", "allocation", "proposals", "tables")}
    summary = {}
    for layer, values in times.items():
        report = {"medians_s":dict(zip(methods, (np.median(values, axis=0)*1e-9).tolist()))}
        if layer in ("allocation", "total"):
            for i, method in enumerate(methods):
                ratios = values[:, i]/values[:, methods.index("guided4")]
                report[method+"_over_guided4"] = dict(median=float(np.median(ratios)),
                                                       low=float(ratios.min()), high=float(ratios.max()))
        summary[layer] = report
    return summary


@torch.inference_mode()
def main(models, dest, name, suite="standard"):
    methods = {"standard":METHODS, "reductions":("split", "reduced", "guided4")}[suite]
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    dest.mkdir(exist_ok=True)
    arch = architecture(models, name)
    net = arch.TAESD(str(models/f"{name}_encoder.pth"), str(models/f"{name}_decoder.pth")).eval()
    z = net.encoder(inputs(models, CALIBRATION))
    rng = np.random.default_rng(5914)
    trials = []
    hashes = {}
    for iteration in range(6):
        result = {}
        for mode in rng.permutation(methods):
            record = write(mode, net, arch, z, dest, name, verify=(iteration == 0))
            group = "descent" if mode == "descent" else "exact"
            pair = (record["hash"], record["assignments"])
            assert hashes.setdefault(group, pair) == pair
            result[mode] = record
            print(iteration, mode, record["total"]*1e-9, record["allocation"]*1e-9, flush=True)
        if iteration:
            trials.append(result)
    report = dict(name=name, records=trials, summary=summarize(trials, methods))
    (dest/"export.json").write_text(json.dumps(report, allow_nan=False)+"\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:3]), *sys.argv[3:])
