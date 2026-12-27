"""Evaluate the storage trade-off against a complete per-channel INT4 decoder."""

from functools import partial
import ctypes
import hashlib
import json
from pathlib import Path
import sys
import time

import torch

from pbqp_budget_search import fit_budget
from pbqp_correlations import correlated
from pbqp_decoder import CALIBRATION, inputs
from pbqp_expand import prepared, quality
from pbqp_feedback import fit_layer
from pbqp_filter_runtime import configure
from pbqp_int4 import fit_dense
from pbqp_packet import file_bytes, load_packet, write_packet
from pbqp_packet_eval import calibrate
from pbqp_preview import architecture
from pbqp_tap_search import fit_switches


def alternatives():
    for domain in ("dense", "sparse", "hybrid", "ball"):
        yield domain, domain, partial(fit_layer, "block", statistics=correlated)
    for mode in ("row", "separate", "joint"):
        yield "adaptive_"+mode, "adaptive", partial(fit_switches, mode)
    for mode in ("weight", "additive", "guarded", "greedy", "joint"):
        yield "budget_"+mode, "budget", partial(fit_budget, mode)
    yield "int4", "int4", fit_dense


def fit_files(net, arch, z, dest, name, *, tap4=False):
    methods = list(alternatives())
    if tap4:
        methods.append(("tap4", "tap4", fit_dense))
    return build(methods, net, arch, z, dest, name)


def build(methods, net, arch, z, dest, name):
    records = {}
    for key, domain, method in methods:
        begin = time.perf_counter()
        data, rows, expected = calibrate(net, z, arch.Block, domain, 1, method)
        path = dest/(key+".bin")
        write_packet(path, name, domain, net.decoder, arch.Block, data)
        size = path.stat().st_size
        assert size == file_bytes(domain) == {"int4":642380, "tap4":676172}.get(domain, 524108)
        assert torch.equal(load_packet(path, arch, name)(z), expected)
        records[key] = dict(file_hash=hashlib.sha256(path.read_bytes()).hexdigest(),
                            seconds=time.perf_counter()-begin, bytes=size, layers=rows)
        print(name, key, records[key]["seconds"], flush=True)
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
