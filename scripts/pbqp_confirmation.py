"""Prespecified complete second-shard test of fixed and adaptive decoders."""

import ctypes
import json
from pathlib import Path
import sys

import numpy as np
import torch

from pbqp_decoder import CALIBRATION, inputs
from pbqp_expand import prepared
from pbqp_filter_runtime import configure
from pbqp_flux_columns import pair, subset
from pbqp_generated import compare
from pbqp_portability import fit_files
from pbqp_preview import architecture


PRIMARY = {
    "adaptive_joint": ("ball", "adaptive_separate", "adaptive_row"),
    "budget_joint": ("budget_guarded", "budget_greedy"),
}


def intervals(scores):
    """Five primary comparisons, Bonferroni-adjusted paired percentile intervals."""
    ids = np.random.default_rng(24680).integers(0, 250, size=(20000, 250))
    results = {}
    for method, controls in PRIMARY.items():
        a = np.array(scores[method]["source"])[ids].mean(axis=1)
        for ctrl in controls:
            b = np.array(scores[ctrl]["source"])[ids].mean(axis=1)
            results[method+"_vs_"+ctrl] = np.quantile(1-a/b, (.005, .995)).tolist()
    return results


def overlap(root, records):
    earlier = []
    for case in ("alphabet", "taps", "metadata"):
        path = root/f"2026-12-27-pbqp-{case}"/"inputs.json"
        info = json.loads(path.read_text())
        earlier.extend(info["samples"])
        if case == "alphabet":
            earlier.extend(info["pilot"])
    assert len(earlier) == 250
    result = {}
    for prop in ("id", "latent", "image"):
        known = {item[prop] for item in earlier}
        current = {item[prop] for item in records}
        result[prop] = dict(intersection=len(known & current), unique=len(current))
    return result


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
    recipes = fit_files(net, arch, z, dest, name, tap4=True)
    table, info = subset(second=True)
    assert table.num_rows == 250
    info["convention"] = "raw"
    sample, _, _ = pair(table, 0)
    plans = {"fp32":net.decoder.to(memory_format=torch.channels_last)}
    for key, row in recipes.items():
        plans[key], row["expansion"] = prepared(dest/(key+".bin"), arch, name,
                                                sample, lib, 63, True)
        plans[key].to(memory_format=torch.channels_last)
        print("Prepared", key, flush=True)
    for plan in plans.values():
        for _ in range(3):
            plan(sample)
    info["samples"], scores = compare(table, lambda z:z, plans, complete=True)
    info["overlap"] = overlap(root, info["samples"])
    for key, result in (("inputs", info), ("fits", recipes), ("test", scores),
                        ("primary", intervals(scores))):
        (dest/(key+".json")).write_text(json.dumps(result, allow_nan=False)+"\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:4]))
