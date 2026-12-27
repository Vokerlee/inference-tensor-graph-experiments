"""Evaluate a photo-calibrated decoder on fixed generated FLUX.1 latents."""

import ctypes
from functools import partial
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from pbqp_decoder import CALIBRATION, inputs
from pbqp_expand import prepared
from pbqp_feedback import fit_layer
from pbqp_filter_runtime import configure
from pbqp_flux_columns import pair, subset
from pbqp_packet import SIZE, load_packet, write_packet
from pbqp_packet_eval import calibrate
from pbqp_quartet_quality import structure
from pbqp_signed import comparison


TRIALS = (
    ("dense", "scalar", 1),
    ("dense", "local", 6),
    ("dense", "block", 1),
    ("dense", "refine", 6),
    ("sparse", "block", 1),
    ("sparse", "local", 6),
    ("sparse", "refine", 6),
    ("hybrid", "local", 0),
    ("hybrid", "local", 6),
    ("hybrid", "block", 1),
    ("hybrid", "refine", 6),
)


def mse(a, b):
    return float((a-b).double().square().mean())


def convention(decoder, table):
    # The card describes scaled, unpacked latents. Resolve the direction
    # of scaling with the FP32 network on eight disjoint records.
    options = dict(raw=lambda v: v, inverse=lambda v: v/.3611+.1159,
                   forward=lambda v: (v-.1159)*.3611)
    errors = {key: [] for key in options}
    pilot = []
    for i in range(8):
        z, image, sample = pair(table, i)
        pilot.append(sample)
        for key, transform in options.items():
            value = decoder(transform(z)).clamp(0, 1)
            errors[key].append(mse(value, image))
    ranked = sorted(errors, key=lambda k: np.mean(errors[k]))
    best, second = ranked[:2]
    print("Convention", best, {k:float(np.mean(v)) for k, v in errors.items()}, flush=True)
    assert np.mean(errors[best]) < .9*np.mean(errors[second])
    return options[best], dict(pilot=pilot, scores=errors, convention=best)


def compare(table, transform, plans, *, transfer=False, budget=False, complete=False):
    rows = {key:dict(source=[], ssim=[], deviation=[], ms=[]) for key in plans}
    rng = np.random.default_rng(108)
    records = []
    indices = np.linspace(8, table.num_rows-1, 64, dtype=int)
    if transfer or budget:
        # Keep all old pilot and comparison items outside this score.
        fresh = np.setdiff1d(np.arange(8, table.num_rows), indices)
        indices = fresh[np.linspace(0, len(fresh)-1, 96, dtype=int)]
        if budget:
            indices = np.setdiff1d(fresh, indices)
            assert len(indices) == 82
    if complete:
        if transfer or budget:
            raise ValueError("use complete only on a separate shard")
        indices = np.arange(table.num_rows)
    for index in indices:
        z, source, sample = pair(table, index)
        z = transform(z)
        records.append(sample)
        outputs = {}
        for key in rng.permutation(list(plans)):
            start = time.perf_counter_ns()
            value = plans[key](z).clamp(0, 1)
            rows[key]["ms"].append((time.perf_counter_ns()-start)/1e6)
            assert torch.isfinite(value).all()
            outputs[key] = value
        for key, value in outputs.items():
            rows[key]["source"].append(mse(value, source))
            rows[key]["deviation"].append(mse(value, outputs["fp32"]))
            rows[key]["ssim"].append(float(structure(value, source).item()))
    assert len({item["latent"] for item in records}) == len(indices)
    for key, row in rows.items():
        row["median_ms"] = float(np.median(row["ms"]))
        for metric in ("source", "ssim", "deviation"):
            row[metric+"_mean"] = float(np.mean(row[metric]))
        for metric in ("source", "deviation"):
            row[metric+"_vs"] = {other:comparison(row[metric], data[metric])
                                 for other, data in rows.items() if key != other and
                                 (metric == "source" or other != "fp32")}
    return records, rows


@torch.inference_mode()
def main(models, root, dest, controls=False, transfer=False, budget=False):
    name = 'taef1'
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
    # Freeze all compression choices before reading any generated pair.
    trials = TRIALS
    if controls:
        from pbqp_quartet_codec import alphabet, nearest
        # Compare nearest-code initialization against explicit enumeration
        # independently of the triangular conditional checks in fit_layer.
        rng = torch.Generator().manual_seed(416)
        for tag in ("ball", "pair12"):
            options = torch.from_numpy(alphabet(tag)[0]).double()
            x = torch.randn((64, 4), dtype=torch.float64, generator=rng)*5
            z0 = nearest(x, torch.ones((64, 1), dtype=x.dtype), tag)
            best = (x[:, None, :]-options).square().sum(dim=-1).amin(dim=1)
            assert torch.allclose((x-z0).square().sum(dim=1), best)
        trials = [(d, "block", 1) for d in ("dense", "sparse", "hybrid", "pair12", "ball")]
    if transfer:
        from pbqp_correlations import correlated
        from pbqp_tap_search import fit_switches
        trials = [(d, "block", 1) for d in ("dense", "sparse", "hybrid", "ball")]
        trials += [("adaptive", mode, 1) for mode in ("row", "separate", "joint")]
    if budget:
        from pbqp_budget_search import fit_budget
        from pbqp_tap_search import fit_switches
        from pbqp_correlations import correlated
        trials = [(d, "block", 1) for d in ("dense", "sparse", "hybrid", "ball")]
        trials.append(("adaptive", "joint", 1))
        trials += [("budget", mode, 1) for mode in ("weight", "additive", "joint")]
    for domain, mode, sweeps in trials:
        key = domain+"_"+mode if sweeps else "hybrid_initial"
        method = partial(fit_layer, mode)
        if transfer:
            method = (partial(fit_switches, mode) if domain == "adaptive" else
                      partial(fit_layer, mode, statistics=correlated))
        if budget:
            if domain == "budget":
                method = partial(fit_budget, mode)
            elif domain == "adaptive":
                method = partial(fit_switches, mode)
            else:
                method = partial(fit_layer, mode, statistics=correlated)
        data, rows, expected = calibrate(net, z, taesd.Block, domain, sweeps, method)
        path = dest/(key+".bin")
        write_packet(path, name, domain, net.decoder, taesd.Block, data)
        assert path.stat().st_size == SIZE
        assert torch.equal(load_packet(path, taesd, name)(z), expected)
        recipes[key] = dict(file_hash=hashlib.sha256(path.read_bytes()).hexdigest(),
                            bytes=SIZE, layers=rows)
        print("Frozen", key, flush=True)
    table, info = subset()
    decoder = net.decoder.to(memory_format=torch.channels_last)
    transform, pilot = convention(decoder, table)
    info.update(pilot)
    sample = transform(pair(table, 0)[0])
    plans = {"fp32":decoder}
    for key, row in recipes.items():
        plans[key], row["expansion"] = prepared(dest/(key+".bin"), taesd, name,
                                                sample, lib, 63, True)
        plans[key].to(memory_format=torch.channels_last)
    for plan in plans.values():
        for _ in range(3):
            plan(sample)
    info["samples"], scores = compare(table, transform, plans, transfer=transfer, budget=budget)
    for name, result in (("inputs", info), ("fits", recipes), ("test", scores)):
        (dest/(name+".json")).write_text(json.dumps(result, allow_nan=False)+"\n")


if __name__ == "__main__":
    if sys.argv[4:] not in ([], ["--controls"], ["--transfer"], ["--budget"]):
        raise SystemExit("expected inputs reports dest [--controls | --transfer | --budget]")
    main(*map(Path, sys.argv[1:4]), controls="--controls" in sys.argv, transfer="--transfer" in sys.argv,
         budget="--budget" in sys.argv)
