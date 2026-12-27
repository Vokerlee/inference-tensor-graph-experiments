"""Confirm local and exact choices under two fixed sources of calibration inputs."""

import ctypes
import json
from pathlib import Path
import sys

import numpy as np
import torch

from pbqp_confirmation import overlap
from pbqp_decoder import CALIBRATION, inputs
from pbqp_expand import prepared
from pbqp_filter_runtime import configure
from pbqp_flux_columns import URL, fetch_columns, pair, subset
from pbqp_generated import compare
from pbqp_order_writer import write
from pbqp_preview import architecture

SOURCES = ("photos", "latents")
MODES = ("descent", "pairs", "guided4")


def calibration(net, models, root):
    photos = net.encoder(inputs(models, CALIBRATION))
    first, _ = subset()
    pilot = json.loads((root/"2026-12-27-pbqp-alphabet"/"inputs.json").read_text())["pilot"]
    # Preserve the input geometry and the number of examples. Use each
    # pilot's central spatial crop without interpolation or normalization.
    rows = [pair(first, i) for i in range(8)]
    assert [row[2] for row in rows] == pilot
    latents = torch.cat([row[0][:, :, 24:40, 24:40] for row in rows])
    assert latents.shape == photos.shape == (8, 16, 16, 16)
    return dict(photos=photos, latents=latents.contiguous())


def contrasts(scores):
    index = np.random.default_rng(95213).integers(0, 250, size=(20000, 250))
    reports = {}
    for source in SOURCES:
        exact = np.array(scores[source+"_guided4"]["source"])
        for method in ("descent", "pairs"):
            key = source+"_"+method
            control = np.array(scores[key]["source"])
            gain = 1-exact[index].mean(1)/control[index].mean(1)
            reports[key] = dict(gain=float(1-exact.mean()/control.mean()),
                                interval=np.quantile(gain, [.00625, .99375]).tolist())
    return reports


def intersections(root, samples):
    result = {"first":overlap(root, samples)}
    for folder in ("confirmation", "third"):
        previous = json.loads((root/f"2026-12-27-pbqp-{folder}"/"inputs.json").read_text())
        result[folder] = {}
        for key in ("image", "latent", "id"):
            seen = {item[key] for item in previous["samples"]}
            current = {item[key] for item in samples}
            result[folder][key] = dict(unique=len(current), intersection=len(current & seen))
    return result


@torch.inference_mode()
def main(models, root, dest):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    dest.mkdir(exist_ok=True)
    name = "taef1"
    arch = architecture(models, name)
    net = arch.TAESD(str(models/f"{name}_encoder.pth"), str(models/f"{name}_decoder.pth")).eval()
    records = {}
    for source, z in calibration(net, models, root).items():
        folder = dest/source
        folder.mkdir()
        for mode in MODES:
            key = source+"_"+mode
            records[key] = write(mode, net, arch, z, folder, name, verify=True)
            print(key, records[key]["hash"], flush=True)
    # No consultation of the fourth shard until all six files are fixed.
    table, info = fetch_columns(URL.replace("00000.parquet", "00003.parquet"), 670837807)
    assert table.num_rows == 250
    sample, _, _ = pair(table, 0)
    lib = configure("packet")
    lib.quantize_input.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                                   ctypes.c_int, ctypes.c_int]
    lib.quantize_input.restype = ctypes.c_float
    plans = {"fp32":net.decoder.to(memory_format=torch.channels_last)}
    for key in records:
        source, mode = key.split("_")
        path = dest/source/(mode+".bin")
        plans[key], _ = prepared(path, arch, name, sample, lib, 63, True)
        plans[key].to(memory_format=torch.channels_last)
    for plan in plans.values():
        for _ in range(3):
            plan(sample)
    info["samples"], scores = compare(table, lambda z:z, plans, complete=True)
    info["overlap"] = intersections(root, info["samples"])
    for key, result in (("inputs", info), ("fits", records), ("primary", contrasts(scores)),
                        ("test", scores)):
        (dest/(key+".json")).write_text(json.dumps(result, allow_nan=False)+"\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:4]))
