"""Separate batching, spatial reuse and worker count in a full checked export."""

import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

from pbqp_correlations import batched, correlated
from pbqp_correlations_eval import exact_cases
from pbqp_decoder import CALIBRATION, inputs
from pbqp_direct import SelectCodes
from pbqp_mask_flow import moments
from pbqp_packet import load_packet
from pbqp_preview import architecture, export


class Statistics:
    def __init__(self, mode, check):
        self.method = {"batch": batched, "reuse": correlated, "patch": moments}[mode]
        self.check = check
        self.layers = []

    def __call__(self, x, target):
        start = time.perf_counter_ns()
        output = self.method(x, target)
        info = dict(height=x.shape[2], width=x.shape[3],
                    elapsed_ns=time.perf_counter_ns()-start)
        if self.check:
            ref = moments(x, target)
            diff = []
            for old, new in zip(ref, output, strict=True):
                norm = max(1., float(np.max(np.abs(old))))
                diff.append(float(np.max(np.abs(old-new)))/norm)
            assert max(diff) < 1e-10, diff
            info["max_scaled"] = diff
        self.layers.append(info)
        return output


@torch.inference_mode()
def main(inputs_dir, library, dest, name):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    dest.mkdir(exist_ok=True)
    tested = exact_cases()
    module = architecture(inputs_dir, name)
    net = module.TAESD(str(inputs_dir/f"{name}_encoder.pth"),
                       str(inputs_dir/f"{name}_decoder.pth")).eval()
    z = net.encoder(inputs(inputs_dir, CALIBRATION))
    rng = random.Random(127447)
    path = dest/"out.bin"
    cases = [("patch", 4), ("batch", 4), ("reuse", 4), ("reuse", 2), ("reuse", 1)]
    solvers = {workers: SelectCodes(library, threads=workers) for workers in (1, 2, 4)}
    calibration = {}
    checks = {}
    trials = []
    hashes = {}
    for rep in range(-1, 5):
        rng.shuffle(cases)
        trial = {}
        for mode, workers in cases:
            key = f"{mode}-{workers}"
            torch.set_num_threads(workers)
            stats = Statistics(mode, rep < 0 and mode != "patch")
            expected, row = export(net, module.Block, z, name, path, solvers[workers], stats)
            assert torch.equal(expected, load_packet(path, module, name)(z))
            assert len(stats.layers) == 33
            assert hashes.setdefault(key, row["sha256"]) == row["sha256"]
            row["moments_ns"] = sum(r["elapsed_ns"] for r in stats.layers)
            row["layer_stats"] = stats.layers
            trial[key] = row
            if rep < 0:
                calibration[key] = expected.clamp(0, 1)
                checks[key] = stats.layers
            print(rep, key, row["moments_ns"], row["export_ns"], flush=True)
        if rep >= 0:
            trials.append(trial)
    mse = {k:float((v-calibration["patch-4"]).double().square().mean())
           for k, v in calibration.items()}
    result = dict(trials=trials, checks=checks, exact_cases=tested, hashes=hashes, calibration_mse=mse)
    (dest/"batch.json").write_text(json.dumps(result, allow_nan=False)+"\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:4]), sys.argv[4])
