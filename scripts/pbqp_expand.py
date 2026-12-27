"""Run compact convolution codes using one weight scale per output channel."""

import ctypes
from functools import partial
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from pbqp_codecs import activation
from pbqp_decoder import CALIBRATION, inputs
from pbqp_filter_runtime import configure, time_decoders
from pbqp_lattice import aligned, byte_grid
from pbqp_native_runtime import OneDNN
from pbqp_packet import DOMAINS, RoundedConv, SIZE, load_packet, write_packet
from pbqp_packet_eval import calibrate, native_reader
from pbqp_quartet import fit
from pbqp_signed import comparison


def prepared(path, architecture, name, x, lib, limit, exact):
    net = load_packet(path, architecture, name)
    records = []
    features = {}
    hooks = []

    def capture(layer, args, output):
        features[layer] = args[0]

    # The reader wraps both residual and upsampling convolutions.
    sites = [(parent, i, child) for parent in net.modules()
             if isinstance(parent, torch.nn.Sequential)
             for i, child in enumerate(parent) if isinstance(child, RoundedConv)]
    assert len(sites) == 33
    for _, _, child in sites:
        hooks.append(child.register_forward_hook(capture))
    net(x)
    for hook in hooks:
        hook.remove()
    for parent, key, part in sites:
        mode = part.unsigned
        layer = part.layer
        sample = features[part]
        count, integers = byte_grid(layer.weight, limit)
        if exact:
            assert count == 64
        op = OneDNN(layer, not mode, list(sample.shape), lib, limit, integers if exact else None)
        scales = op.scale[:, None, None, None]
        rounded = (layer.weight/scales).round().clamp(-limit, limit)*scales
        if exact:
            assert torch.equal(rounded, layer.weight)
        bias = layer.bias.double() if layer.bias is not None else None
        ref = F.conv2d(activation(sample, mode).double(), rounded.double(), bias, padding=1)
        result = op(sample)
        discrepancy = float((ref-result.double()).abs().max())
        assert discrepancy < 1e-4, discrepancy
        records.append(dict(exact_rows=count, max_error=discrepancy,
                            mse=float((layer.weight-rounded).double().square().mean())))
        parent[key] = op
    assert len(records) == 33
    return net, records


def quality(net, plans, images, files):
    output = {key:dict(source=[], deviation=[]) for key in plans}
    for path in files:
        x = inputs(images, path.name).contiguous(memory_format=torch.channels_last)
        z = net.encoder(x).contiguous(memory_format=torch.channels_last)
        ref = net.decoder(z).clamp(0, 1)
        for key, plan in plans.items():
            value = plan(z).clamp(0, 1)
            assert torch.isfinite(value).all()
            row = output[key]
            row["source"].append(float((value-x).double().square().mean()))
            row["deviation"].append(float((value-ref).double().square().mean()))
    for key, row in output.items():
        for metric in ("source", "deviation"):
            row[metric+"_mse"] = float(np.mean(row[metric]))
            row[metric+"_vs"] = {other:comparison(row[metric], data[metric])
                                 for other, data in output.items() if key != other}
    return output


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
    flags = set(Path("/proc/cpuinfo").read_text().split())
    limit = 127 if "avx512_vnni" in flags or "avx_vnni" in flags else 63
    net = taesd.TAESD(str(models/f"{name}_encoder.pth"), str(models/f"{name}_decoder.pth")).eval()
    z = net.encoder(inputs(models, CALIBRATION))
    recipes = {}
    for domain in DOMAINS:
        for snap in (False, True):
            key = domain+("_grid" if snap else "_round")
            begin = time.perf_counter()
            method = partial(fit, initializer=partial(aligned, limit=limit)) if snap else fit
            data, rows, expected = calibrate(net, z, taesd.Block, domain, 6, method)
            path = dest/(key+".bin")
            write_packet(path, name, domain, net.decoder, taesd.Block, data)
            assert path.stat().st_size == SIZE
            assert torch.equal(load_packet(path, taesd, name)(z), expected)
            recipes[key] = dict(file_hash=hashlib.sha256(path.read_bytes()).hexdigest(),
                                seconds=time.perf_counter()-begin, bytes=SIZE, layers=rows)
            print(key, recipes[key]["seconds"], flush=True)
    torch.set_num_threads(1)
    samples = [v.contiguous(memory_format=torch.channels_last) for v in z.split(1)]
    plans = {}
    for key, row in recipes.items():
        path = dest/(key+".bin")
        plans[key], row["expansion"] = prepared(path, taesd, name, samples[0], lib, limit,
                                                key.endswith("_grid"))
        print(key, sum(r["exact_rows"] for r in row["expansion"]), flush=True)
    packet = dest/"hybrid_round.bin"
    plans["packed"] = load_packet(packet, taesd, name, native_reader(lib))
    plans["same_grid_packed"] = load_packet(dest/"hybrid_grid.bin", taesd, name, native_reader(lib))
    for plan in (net.decoder, net.encoder, *plans.values()):
        plan.to(memory_format=torch.channels_last)
    timings = time_decoders({"fp32":net.decoder, **plans}, samples)
    timings["limit"] = limit
    (dest/"timing.json").write_text(json.dumps(timings)+"\n")
    (dest/"fits.json").write_text(json.dumps(recipes)+"\n")
    files = sorted(images.glob("*.jpg"))
    ids = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    assert ids == json.loads((root/"2026-12-27-pbqp-prune/test/test.json").read_text())
    errors = quality(net, plans, images, files)
    (dest/"test.json").write_text(json.dumps(errors)+"\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:5]), sys.argv[5])
