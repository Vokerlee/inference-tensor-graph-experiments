"""Search nine-way tap combinations with exact integer residual accounting."""

import ctypes
from functools import partial, lru_cache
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
from pbqp_recombine import UNITS, ROWS, evaluate, fit, optimize


def embed(codes, steps, gram, cross, tables):
    """Factor the within- and cross-tap variation of the actual candidates.

    The first label is the origin. Each of the remaining 72 vectors
    has support on the 64 input channels at its own kernel position.
    """
    metric, g = geometry(codes, steps, gram, cross)
    return factor(metric, g, tables)


def geometry(codes, steps, gram, cross):
    """Form the common label metric and the field in physical order."""
    values = codes*steps.double().numpy().reshape(ROWS, 9, 1, 1)
    w = values[:, :, 0].reshape(ROWS, -1)
    delta = values[:, :, 1:]-values[:, :, :1]
    field = (w@gram-cross).reshape(ROWS, 9, 64)
    g = (delta*field[:, :, None]).sum(axis=3).reshape(ROWS, 72)
    h = gram.reshape(9, 64, 9, 64)
    metric = np.empty((ROWS, 9, 8, 9, 8), np.float64)
    for i in range(9):
        for j in range(i, 9):
            block = (delta[:, i]@h[i, :, j, :])@delta[:, j].transpose(0, 2, 1)
            metric[:, i, :, j, :] = block
            metric[:, j, :, i, :] = block.transpose(0, 2, 1)
    metric = metric.reshape(ROWS, 72, 72)
    return metric, g


def factor(metric, g, tables):
    """Consume a working copy of the label metric in search order."""
    # Regularize only the guide. Never change any target integer cost.
    damping = np.maximum(1e-18, np.diagonal(metric, axis1=1, axis2=2).max(1)*1e-8)
    metric += damping[:, None, None]*np.eye(72)
    u = np.linalg.cholesky(metric[:, ::-1, ::-1]*UNITS)[:, ::-1, ::-1].copy()
    center = np.linalg.solve(u, g[:, :, None]*UNITS)
    raw = np.concatenate((center.transpose(0, 2, 1), u), axis=1).reshape(ROWS, -1)
    # Choose the largest safe power of two for each individual row.
    peak = np.maximum(1, np.abs(raw).max(1))
    max_cost = np.maximum(1, np.abs(tables).max(1))
    cap = np.minimum(4999999/peak, np.sqrt(1e15/max_cost))
    assert np.isfinite(cap).all() and cap.min() >= 1
    multiplier = 2**np.floor(np.log2(np.minimum(cap, 1024))).astype(np.int64)
    basis = np.rint(raw*multiplier[:, None]).astype(np.int64)
    return np.column_stack((multiplier**2, basis))


@lru_cache(maxsize=1)
def kernel(library):
    method = ctypes.CDLL(str(Path(library).resolve())).solve_squares
    method.restype = ctypes.c_int
    method.argtypes = [ctypes.c_void_p]*3+[ctypes.c_int]*3
    return method


def guided(tables, guide, threads, aliases=True, *, library="orders.so"):
    size = len(tables)
    assert tables.flags.c_contiguous and guide.flags.c_contiguous
    assert tables.dtype == guide.dtype == np.int64
    assert tables.shape == (size, 2997) and guide.shape == (size, 5257)
    output = np.empty((size, 31), np.int64)
    if kernel(library)(tables.ctypes.data, guide.ctypes.data, output.ctypes.data, size,
                threads, int(aliases)):
        raise ValueError("invalid input range, nontriangular basis or inconsistent objective")
    return output


class Observer:
    def __init__(self):
        self.rows = []
        self.guides = []
        self.rng = np.random.default_rng(9454)

    def __call__(self, codes, steps, gram, cross, tables, probe):
        times = {}
        outputs = {}
        # Measure in the units available at export time, one 64-row layer.
        for mode in self.rng.permutation(["project", "residual"]):
            start = time.perf_counter_ns()
            if mode == "project":
                outputs[mode] = optimize(tables, 9, 4)
            else:
                guide = embed(codes, steps, gram, cross, tables)
                times["guide"] = time.perf_counter_ns()-start
                outputs[mode] = guided(tables, guide, 4)
            times[mode] = time.perf_counter_ns()-start
        exact = outputs["residual"]
        np.testing.assert_array_equal(outputs["project"][:, :30], exact[:, :30])
        np.testing.assert_array_equal(evaluate(tables, exact[:, 21:30]), exact[:, 20])
        self.guides.append(guide[probe].copy())
        self.rows.append(dict(timings_ns=times, smallest_scale=int(guide[:, 0].min()),
                              visited={k:int(r[:, 30].sum()) for k,r in outputs.items()}))
        print(len(self.rows), times, self.rows[-1]["visited"], flush=True)
        return exact


@torch.inference_mode()
def main(models, dest, name):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    dest.mkdir(exist_ok=True)
    arch = architecture(models, name)
    net = arch.TAESD(str(models/f"{name}_encoder.pth"), str(models/f"{name}_decoder.pth")).eval()
    z = net.encoder(inputs(models, CALIBRATION))
    probes, observe = [], Observer()
    select = partial(fit, "exact", probes=probes, planner=observe)
    data, rows, expected = calibrate(net, z, arch.Block, "ball", 1, select)
    path = dest/"exact.bin"
    write_packet(path, name, "ball", net.decoder, arch.Block, data)
    assert path.stat().st_size == 524108 and torch.equal(load_packet(path, arch, name)(z), expected)
    records, guide = np.stack(probes), np.stack(observe.guides)
    assert records.shape == (33, 3028)
    np.savez_compressed(dest/"sample.npz", records=records, guide=guide)
    result = dict(name=name, checks=observe.rows, file_hash=hashlib.sha256(path.read_bytes()).hexdigest(),
                  proposals_ns=sum(row["proposals_ns"] for row in rows))
    (dest/"squares.json").write_text(json.dumps(result, allow_nan=False)+"\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:3]), sys.argv[3])
