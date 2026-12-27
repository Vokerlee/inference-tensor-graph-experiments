"""Evaluate feedback order recombination on a complete unexamined third shard."""

import ctypes
from functools import partial
import json
from pathlib import Path
import sys

import numpy as np
import torch

from pbqp_confirmation import overlap
from pbqp_decoder import CALIBRATION, inputs
from pbqp_expand import prepared
from pbqp_filter_runtime import configure
from pbqp_flux_columns import pair, third_shard
from pbqp_generated import compare
from pbqp_int4 import fit_dense
from pbqp_portability import alternatives, build
from pbqp_preview import architecture
from pbqp_recombine import fit
from pbqp_squares import embed, guided


CONTROLS = ("ball", "intact", "descent", "adaptive_joint")


def intervals(scores):
    """Four planned comparisons with two-sided 98.75% paired intervals."""
    ids = np.random.default_rng(43019).integers(0, 250, size=(20000, 250))
    a = np.array(scores["exact"]["source"])[ids].mean(axis=1)
    results = {}
    for ctrl in CONTROLS:
        b = np.array(scores[ctrl]["source"])[ids].mean(axis=1)
        results[ctrl] = np.quantile(1-a/b, (.00625, .99375)).tolist()
    return results


def plan(codes, steps, gram, cross, tables, probe):
    return guided(tables, embed(codes, steps, gram, cross, tables), 4)


def recipes():
    for key, domain, method in alternatives():
        if key in {"dense", "sparse", "ball", "adaptive_joint", "budget_joint", "int4"}:
            yield key, domain, method
    yield "tap4", "tap4", fit_dense
    # Compute all three recommendations under each trajectory. These fits are
    # diagnostic. The timed writer prices the algorithms separately.
    for key in ("intact", "descent", "exact"):
        yield key, "ball", partial(fit, key, probes=[], planner=plan)


@torch.inference_mode()
def main(models, root, dest):
    name = "taef1"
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
    files = build(recipes(), net, arch, z, dest, name)
    table, info = third_shard()
    assert table.num_rows == 250
    info["convention"] = "raw"
    sample, _, _ = pair(table, 0)
    plans = {"fp32":net.decoder.to(memory_format=torch.channels_last)}
    for key, row in files.items():
        plans[key], row["expansion"] = prepared(dest/(key+".bin"), arch, name,
                                                sample, lib, 63, True)
        plans[key].to(memory_format=torch.channels_last)
        print("Prepared", key, flush=True)
    for plan in plans.values():
        for _ in range(3):
            plan(sample)
    info["samples"], scores = compare(table, lambda z:z, plans, complete=True)
    info["overlap_first"] = overlap(root, info["samples"])
    second = json.loads((root/"2026-12-27-pbqp-confirmation"/"inputs.json").read_text())
    info["overlap_second"] = {}
    for prop in ("id", "latent", "image"):
        known = {item[prop] for item in second["samples"]}
        current = {item[prop] for item in info["samples"]}
        info["overlap_second"][prop] = dict(intersection=len(known & current), unique=len(current))
    for key, result in (("inputs", info), ("fits", files), ("test", scores),
                        ("primary", intervals(scores))):
        (dest/(key+".json")).write_text(json.dumps(result, allow_nan=False)+"\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:4]))
