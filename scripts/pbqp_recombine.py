"""Recombine orders under a fixed codebook. No change to the deployed reader."""

import ctypes
from functools import lru_cache, partial
import hashlib
from itertools import product
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from pbqp_codecs import activation, grouped, kernels
from pbqp_correlations import correlated
from pbqp_decoder import CALIBRATION, inputs
from pbqp_expand import prepared, quality
from pbqp_feedback import causal, fit_layer
from pbqp_filter_runtime import configure
from pbqp_lattice import aligned, byte_grid
from pbqp_packet import load_packet, write_packet
from pbqp_packet_eval import calibrate
from pbqp_preview import architecture
from pbqp_quartet_codec import decode, encode

ROWS, TAPS, CHANNELS = 64, 9, 64
MODES = ("intact", "descent", "exact")
PAIR = np.triu_indices(TAPS, 1)
UNITS = 10**12


@lru_cache(maxsize=1)
def kernel(library):
    solve = ctypes.CDLL(str(Path(library).resolve())).combine_orders
    solve.restype = None
    solve.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    return solve


def propose(solver, program, original, steps, initial, gram, cross, *, pool=None):
    """Move whole taps before factorization and restore the physical kernel."""
    @torch.inference_mode()
    def rotation(shift):
        if pool is not None and torch.get_num_threads() != 1:
            raise RuntimeError("concurrent proposals require one thread per rotation")
        order = np.roll(np.arange(TAPS), -shift)
        index = (order[:, None]*CHANNELS+np.arange(CHANNELS)).ravel()
        z, _ = causal(solver, original[:, index], "block", program, "ball",
                      steps[:, order], initial[:, order], gram[np.ix_(index, index)],
                      cross[:, index], 1)
        return z[:, np.argsort(order)].numpy().reshape(ROWS, TAPS, CHANNELS)

    schedule = map if pool is None else pool.map
    return np.stack(list(schedule(rotation, range(TAPS))), axis=2)


def costs(codes, steps, gram, cross, energy):
    """Index by output row, spatial tap, proposed traversal, input channel."""
    weights = codes*steps.double().numpy().reshape(ROWS, TAPS, 1, 1)
    w = weights[:, :, 0, :].reshape(ROWS, -1)
    delta = weights-weights[:, :, :1, :]
    field = w@gram-cross
    base = ((field-cross)*w).sum(axis=1)+energy
    h = gram.reshape(TAPS, CHANNELS, TAPS, CHANNELS)
    linear = 2*np.einsum("riua,ria->riu", delta, field.reshape(ROWS, TAPS, CHANNELS))
    unary = linear.copy()
    for i in range(TAPS):
        unary[:, i] += (delta[:, i]@h[i, :, i, :]*delta[:, i]).sum(axis=2)
    edges = [2*(delta[:, i]@h[i, :, j, :])@delta[:, j].transpose(0, 2, 1)
             for i, j in zip(*PAIR)]
    combined = np.column_stack((unary.reshape(ROWS, -1), np.stack(edges, axis=1).reshape(ROWS, -1)))
    np.testing.assert_array_equal(combined[:, :TAPS*TAPS:TAPS], 0.)
    scaled = np.rint(combined*UNITS)
    assert np.abs(scaled).max() < 10**15
    return base, np.ascontiguousarray(scaled, dtype=np.int64)


@lru_cache(maxsize=1)
def replay(library):
    run = ctypes.CDLL(str(Path(library).resolve())).replay_orders
    run.restype = ctypes.c_int
    run.argtypes = [ctypes.c_void_p]*2+[ctypes.c_int]*3
    return run


def improve(tables, mode, workers, library):
    """The last result slot holds the selected local solution, without a proof."""
    if tables.shape != (ROWS, 2997) or tables.dtype != np.int64 or not tables.flags.c_contiguous:
        raise ValueError("expected contiguous signed integer row costs")
    output = np.empty((ROWS, 31), np.int64)
    method = {"descent":4, "pairs":5}[mode]
    if replay(library)(tables.ctypes.data, output.ctypes.data, ROWS, method, workers):
        raise ValueError("invalid row costs or worker count")
    np.testing.assert_array_equal(evaluate(tables, output[:, 21:30]), output[:, 20])
    return output


def optimize(tables, labels, threads, *, library="orders.so"):
    assert tables.shape == (ROWS, 2997) and tables.dtype == np.int64
    assert tables.flags.c_contiguous and labels in (3, 9)
    out = np.empty((ROWS, 31), np.int64)
    kernel(library)(tables.ctypes.data, out.ctypes.data, labels, threads)
    assert (out[:, -1] >= 1).all()
    assert (out[:, 20] <= out[:, 10]).all() and (out[:, 10] <= out[:, 0]).all()
    assert (out[:, 0] <= 0).all()
    return out


def evaluate(tables, choices):
    """Independent gather for one plan per row or many plans on one row."""
    rows = np.arange(len(tables))[:, None]
    unary = tables[:, :81].reshape(-1, TAPS, TAPS)
    pairs = tables[:, 81:].reshape(-1, 36, TAPS, TAPS)
    return (unary[rows, np.arange(TAPS), choices].sum(1)
            + pairs[rows, np.arange(36), choices[:, PAIR[0]], choices[:, PAIR[1]]].sum(1))


@lru_cache(maxsize=1)
def small_domain():
    return np.array(list(product(range(3), repeat=TAPS)), dtype=np.int64)


def check(tables, result, probe, *, library="orders.so"):
    for offset in (0, 10, 20):
        choices = result[:, offset+1:offset+10]
        assert choices.min() >= 0 and choices.max() < TAPS
        np.testing.assert_array_equal(evaluate(tables, choices), result[:, offset])
    # Positive control: exact enumeration with three available orders at every tap.
    small = optimize(tables, 3, 1, library=library)
    direct = evaluate(tables[probe:probe+1], small_domain())
    assert small[probe, 20] == direct.min()


def fit(mode, program, layer, dense, current, skip, pos, domain, sweeps, solver, *, probes, planner=None,
        audit=True, library="orders.so", pool=None, include_base=False):
    started = time.perf_counter_ns()
    assert domain == "ball" and sweeps == 1
    x = activation(current, pos != 0)
    target = F.conv2d(dense.double(), layer.weight.double(), padding=1)
    if pos == 4:
        target -= skip
    gram, cross, energy = correlated(x, target)
    gram = (gram+gram.T)*.5
    original = grouped(layer.weight).double().flatten(1).numpy()
    initial, steps = aligned(layer.weight, domain, 63)
    start = time.perf_counter_ns()
    codes = propose(solver, program, original, steps, initial, gram, cross, pool=pool)
    proposed = time.perf_counter_ns()
    base, tables = costs(codes, steps, gram, cross, energy)
    built = time.perf_counter_ns()
    probe = (len(probes)*23) % ROWS
    if planner is None:
        result = optimize(tables, 9, 4, library=library)
    elif include_base:
        result = planner(codes, steps, gram, cross, tables, probe, base=base)
    else:
        result = planner(codes, steps, gram, cross, tables, probe)
    solved = time.perf_counter_ns()
    if audit:
        check(tables, result, probe, library=library)
    probes.append(np.concatenate((tables[probe], result[probe])))
    decisions = result[:, 21:30]
    ranks = (np.arange(TAPS)-decisions) % TAPS
    selection = 2 if mode == 'pairs' else MODES.index(mode)
    start_col = 10*selection
    labels = result[:, start_col+1:start_col+10]
    selected = codes[np.arange(ROWS)[:, None], np.arange(TAPS), labels]
    z = torch.from_numpy(selected.reshape(initial.shape))
    data = encode(z, steps, domain)
    bank = decode(data, domain)
    assert torch.equal(bank, kernels(z.float()*steps)) and byte_grid(bank, 63)[0] == ROWS
    after = (F.conv2d(x.double(), bank.double(), padding=1)-target).square().mean((0,2,3))
    predicted = base[:, None]+result[:, [0, 10, 20]]/UNITS
    np.testing.assert_allclose(after.numpy(), predicted[:, selection], atol=1e-9, rtol=1e-8)
    report = dict(original=float(base.mean()), proposals_ns=proposed-start, tables_ns=built-proposed,
                  search_ns=solved-built, total_ns=time.perf_counter_ns()-started,
                  local=predicted.mean(0).tolist(), actual=float(after.mean()),
                  strict_vs_intact=int((result[:, 20] < result[:, 0]).sum()),
                  strict_vs_descent=int((result[:, 20] < result[:, 10]).sum()),
                  visit_total=int(result[:, -1].sum()), visit_max=int(result[:, -1].max()),
                  chosen_ranks=np.bincount(ranks.flatten(), minlength=TAPS).tolist())
    return bank, report, data


def fit_files(net, arch, z, dest, name):
    records, probes = {}, {}
    for key in ("ball", *MODES):
        probes[key] = []
        method = (partial(fit_layer, "block", statistics=correlated) if key == "ball"
                  else partial(fit, key, probes=probes[key]))
        begin = time.perf_counter()
        data, rows, expected = calibrate(net, z, arch.Block, "ball", 1, method)
        path = dest/(key+".bin")
        write_packet(path, name, "ball", net.decoder, arch.Block, data)
        assert path.stat().st_size == 524108
        assert torch.equal(load_packet(path, arch, name)(z), expected)
        records[key] = dict(file_hash=hashlib.sha256(path.read_bytes()).hexdigest(),
                            seconds=time.perf_counter()-begin, bytes=524108, layers=rows)
        print(name, key, records[key]["seconds"], flush=True)
    np.savez_compressed(dest/"probes.npz", **{k: np.stack(probes[k]) for k in MODES})
    return records


@torch.inference_mode()
def main(models, root, images, dest, name):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    dest.mkdir(exist_ok=True)
    lib = configure("packet")
    lib.quantize_input.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                                   ctypes.c_int, ctypes.c_int]
    lib.quantize_input.restype = ctypes.c_float
    arch = architecture(models, name)
    net = arch.TAESD(str(models/f"{name}_encoder.pth"), str(models/f"{name}_decoder.pth")).eval()
    z = net.encoder(inputs(models, CALIBRATION))
    recipes = fit_files(net, arch, z, dest, name)
    torch.set_num_threads(1)
    sample = z[:1].contiguous(memory_format=torch.channels_last)
    plans = {}
    for key, row in recipes.items():
        path = dest/(key+".bin")
        plans[key], row["expansion"] = prepared(path, arch, name, sample, lib, 63, True)
    for plan in (net.decoder, net.encoder, *plans.values()):
        plan.to(memory_format=torch.channels_last)
    (dest/"fits.json").write_text(json.dumps(recipes, allow_nan=False)+"\n")
    files = sorted(images.glob("*.jpg"))
    ids = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    assert ids == json.loads((root/"2026-12-27-pbqp-prune/test/test.json").read_text())
    errors = quality(net, plans, images, files)
    (dest/"test.json").write_text(json.dumps(errors, allow_nan=False)+"\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:5]), sys.argv[5])
