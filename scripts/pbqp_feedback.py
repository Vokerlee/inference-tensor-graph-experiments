"""Separate causal rounding, code geometry and local PBQP refinement."""

import ctypes
from functools import partial
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from pbqp_codecs import grouped
from pbqp_decoder import CALIBRATION, inputs
from pbqp_expand import prepared, quality
from pbqp_filter_runtime import configure
from pbqp_lattice import aligned
from pbqp_mask_flow import moments
from pbqp_packet import SIZE, load_packet, write_packet
from pbqp_packet_eval import calibrate
from pbqp_quartet import fit
from pbqp_quartet_codec import alphabet


def check_moves(upper, rhs, scale, code, domain, width):
    """Independently enumerate four moves in the first row."""
    if domain in ("int4", "tap4"):
        assert width == 4
        options = np.indices((16,)*4, dtype=np.int16).reshape(4, -1).T-8
    else:
        options = np.arange(-4, 4)[:, None] if width == 1 else alphabet(domain)[0]
    w = code[0].flatten().numpy()*scale[0].double().flatten().numpy().repeat(64)
    for p in (0, 256, 512, 576-width):
        take = slice(p, p+width)
        block = upper[take, take]
        desired = rhs[0, take]-w[:p]@upper[:p, take]
        candidates = options.astype(np.float64)*float(scale[0, p//64, 0, 0])
        best = np.square(candidates@block-desired).sum(axis=1).min()
        actual = np.square(w[take]@block-desired).sum()
        assert abs(actual-best) < 1e-10


def causal(solver, original, mode, program, domain, scale, initial, gram, cross, passes):
    # With current rounded inputs and corrected targets, the linear term
    # generally differs from W H. Add a ridge centered on the trained row.
    start = time.perf_counter_ns()
    ridge = .01*float(np.diag(gram).mean())
    assert ridge > 0
    matrix = gram+ridge*np.eye(gram.shape[0])
    linear = cross+ridge*original
    upper = np.linalg.cholesky(matrix[::-1, ::-1])[::-1, ::-1].copy()
    rhs = np.linalg.solve(upper, linear.T).T
    assert np.allclose(upper@upper.T, matrix, rtol=1e-10, atol=1e-12)
    assert np.allclose(rhs@upper.T, linear, rtol=1e-10, atol=1e-12)
    factors = time.perf_counter_ns()-start
    width = 1 if mode == "scalar" else 4
    prefix = "scalar-" if width == 1 else "block-"
    search_domain = "int4" if domain == "tap4" else domain
    proposal, info = solver(program, prefix+search_domain, scale, initial, upper, rhs, 1)
    check_moves(upper, rhs, scale, proposal, domain, width)

    def loss(code):
        w = (code.double()*scale.double()).flatten(1).numpy()
        raw = np.sum((w@gram-2*cross)*w, axis=1)
        factored = np.square(w@upper-rhs).sum(axis=1)-np.square(rhs).sum(axis=1)
        penalty = ridge*np.sum((w-2*original)*w, axis=1)
        assert np.allclose(raw+penalty, factored, rtol=1e-9, atol=1e-10)
        return raw

    # Compare complete rows under the undamped objective. Give feedback
    # controls the same safeguard even when no further search is requested.
    accept = loss(proposal) < loss(initial)
    code = torch.where(torch.from_numpy(accept)[:, None, None, None], proposal, initial)
    info.update(factor_ns=factors, accepted=int(accept.sum()), ridge=ridge,
                feedback_ns=info["search_ns"], width=width)
    if mode == "refine":
        code, last = solver(program, domain, scale, code, gram, cross, passes-1)
        info["refinement"] = last
        info["search_ns"] += last["search_ns"]
    return code, info


def fit_layer(mode, program, layer, dense, current, skip, pos, domain, sweeps, solver,
              statistics=moments):
    if mode != "local":
        original = grouped(layer.weight).double().flatten(1).numpy()
        solver = partial(causal, solver, original, mode)
    return fit(program, layer, dense, current, skip, pos, domain, sweeps, solver,
               initializer=partial(aligned, limit=63), statistics=statistics)


@torch.inference_mode()
def main(models, root, images, dest, name):
    known = json.loads((root/"2026-12-27-pbqp-sat/capture/manifest.json").read_text())
    for path in models.iterdir():
        if path.is_file():
            assert hashlib.sha256(path.read_bytes()).hexdigest() == known[path.name]
    sys.path.insert(0, str(models.resolve()))
    import taesd

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    dest.mkdir(exist_ok=True)
    lib = configure("packet")
    lib.quantize_input.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                                   ctypes.c_int, ctypes.c_int]
    lib.quantize_input.restype = ctypes.c_float
    net = taesd.TAESD(str(models/f"{name}_encoder.pth"), str(models/f"{name}_decoder.pth")).eval()
    z = net.encoder(inputs(models, CALIBRATION))
    recipes = {}
    for domain in ("dense", "sparse", "hybrid"):
        for mode in ("scalar", "block", "local", "refine"):
            if mode == "scalar" and domain != "dense":
                continue
            key = domain+"_"+mode
            begin = time.perf_counter()
            method = partial(fit_layer, mode)
            data, rows, expected = calibrate(net, z, taesd.Block, domain, 6, method)
            path = dest/(key+".bin")
            write_packet(path, name, domain, net.decoder, taesd.Block, data)
            assert path.stat().st_size == SIZE
            assert torch.equal(load_packet(path, taesd, name)(z), expected)
            recipes[key] = dict(file_hash=hashlib.sha256(path.read_bytes()).hexdigest(),
                                seconds=time.perf_counter()-begin, bytes=SIZE, layers=rows)
            print(key, recipes[key]["seconds"], flush=True)
    torch.set_num_threads(1)
    sample = z[:1].contiguous(memory_format=torch.channels_last)
    plans = {}
    for key, row in recipes.items():
        path = dest/(key+".bin")
        plans[key], row["expansion"] = prepared(path, taesd, name, sample, lib, 63, True)
    for plan in (net.decoder, net.encoder, *plans.values()):
        plan.to(memory_format=torch.channels_last)
    (dest/"fits.json").write_text(json.dumps(recipes)+"\n")
    files = sorted(images.glob("*.jpg"))
    ids = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    assert ids == json.loads((root/"2026-12-27-pbqp-prune/test/test.json").read_text())
    errors = quality(net, plans, images, files)
    (dest/"test.json").write_text(json.dumps(errors)+"\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:5]), sys.argv[5])
