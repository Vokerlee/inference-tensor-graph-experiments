"""Evaluate the impact of receptive-field overlap on whole-file preparation."""

import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

from pbqp_correlations import batched, correlated
from pbqp_decoder import CALIBRATION, inputs
from pbqp_direct import SelectCodes
from pbqp_export_benchmark import summaries
from pbqp_mask_flow import moments
from pbqp_packet import load_packet
from pbqp_preview import architecture, export


def exact_cases():
    gen = torch.Generator().manual_seed(519)
    checked = 0
    for h, w in ((3, 3), (3, 9), (8, 5), (11, 10)):
        x = torch.randint(-6, 9, (2, 64, h, w), generator=gen)
        y = torch.randint(-8, 10, x.shape, generator=gen)
        for data in (x, x.flip(3), x.flip(2), torch.ones_like(x)):
            reference = moments(data, y.double())
            for method in (batched, correlated):
                for a, b in zip(reference, method(data, y), strict=True):
                    np.testing.assert_array_equal(a, b)
            checked += 1
    return checked


class Statistics:
    def __init__(self, mode):
        self.mode = mode
        self.layers = []

    def __call__(self, x, target):
        start = time.perf_counter_ns()
        method = moments if self.mode == "patch" else correlated
        output = method(x, target)
        info = dict(height=x.shape[2], width=x.shape[3],
                    elapsed_ns=time.perf_counter_ns()-start)
        if self.mode == "verify":
            ref = moments(x, target)
            interior, _, _ = correlated(x, target, correct=False)
            diff = []
            for old, new in zip(ref, output):
                norm = max(1., float(np.max(np.abs(old))))
                diff.append(float(np.max(np.abs(old-new)))/norm)
            assert max(diff) < 1e-10, diff
            info["max_scaled"] = diff
            info["uncorrected"] = float(np.linalg.norm(interior-ref[0])/np.linalg.norm(ref[0]))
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
    direct = SelectCodes(library)
    rng = random.Random(91966)
    path = dest/"out.bin"
    calibration = {}
    trials = []
    hashes = {}
    for rep in range(-1, 5):
        cases = ["patch", "tree"]
        rng.shuffle(cases)
        trial = {}
        for mode in cases:
            stats = Statistics("verify" if mode == "tree" and rep < 0 else mode)
            expected, row = export(net, module.Block, z, name, path, direct, stats)
            assert torch.equal(expected, load_packet(path, module, name)(z))
            assert len(stats.layers) == 33
            assert hashes.setdefault(mode, row["sha256"]) == row["sha256"]
            row["moments_ns"] = sum(r["elapsed_ns"] for r in stats.layers)
            row["layer_stats"] = stats.layers
            trial[mode] = row
            if rep < 0:
                calibration[mode] = expected.clamp(0, 1)
            print(rep, mode, row["moments_ns"], row["export_ns"], flush=True)
        if rep < 0:
            checks = trial["tree"]["layer_stats"]
        else:
            trials.append(trial)
    mse = float((calibration["patch"]-calibration["tree"]).double().square().mean())
    result = dict(trials=trials, checks=checks, exact_cases=tested, hashes=hashes, calibration_mse=mse)
    for key in ("export_ns", "moments_ns", "selection_ns", "factors_ns"):
        result[key] = summaries(trials, key)
    (dest/"moments.json").write_text(json.dumps(result, allow_nan=False)+"\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:4]), sys.argv[4])
