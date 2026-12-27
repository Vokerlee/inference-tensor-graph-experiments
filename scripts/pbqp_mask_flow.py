"""Mask-only pruning across all 30 TAESD3 residual convolutions."""

import copy
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from pbqp_decoder import CALIBRATION, inputs
from pbqp_prune import DROP
from pbqp_signed import SCALE, comparison, encode, row_model


STATIC = ("wanda", "single", "restart", "pair")
SEQUENTIAL = ("self", "target", "residual")
N = 64


def moments(x, residual):
    h = torch.zeros((576, 576), dtype=torch.float64)
    cross = torch.zeros((64, 576), dtype=torch.float64)
    energy = torch.zeros(64, dtype=torch.float64)
    count = 0
    for i, image in enumerate(x.double().split(1)):
        patch = F.unfold(image, kernel_size=3, padding=1).reshape(64, 9, -1)
        packed = patch.transpose(0, 1).reshape(576, -1)
        h.addmm_(packed, packed.T)
        if residual is not None:
            err = residual[i].flatten(1)
            cross.addmm_(err, packed.T)
            energy += err.square().sum(dim=1)
        count += packed.shape[1]
    return (h/count).numpy(), (cross/count).numpy(), (energy/count).numpy()


def masked(layer, labels):
    w = layer.weight.permute(0, 2, 3, 1).contiguous()
    indicators = torch.from_numpy(DROP[np.array(labels)])
    assert indicators.shape == (64, 144, 4)
    assert (indicators.sum(dim=-1) == 2).all()
    return (w*(1-indicators.view_as(w).float())).permute(0, 3, 1, 2).contiguous()


def predict(program, layer, x, residual, static):
    started = time.perf_counter_ns()
    assert layer.weight.shape == (64, 64, 3, 3)
    assert layer.padding == layer.stride == layer.dilation == (1, 1)
    h, cross, energy = moments(x, residual)
    reference = layer.weight.double().permute(0, 2, 3, 1).flatten(1).numpy()
    captured = time.perf_counter_ns()
    body = bytearray(encode([N]))
    constants = []
    labels = {"wanda": []} if static else {}
    for i, w in enumerate(reference):
        data, constant, seeds = row_model(h, w, cross[i], energy[i])
        body.extend(data)
        constants.append(constant)
        if static:
            labels["wanda"].append(seeds[1].tolist())
    packed = time.perf_counter_ns()
    env = dict(os.environ, OMP_PROC_BIND="close", OMP_PLACES="threads")
    command = [program, "--layer" if static else "--paired-layer"]
    result = subprocess.run(command, input=body, capture_output=True, timeout=60, env=env)
    if result.returncode:
        raise RuntimeError(result.stderr.decode()[-1500:])
    _, _, *bindings = result.stderr.decode().split()
    assert len(set(bindings)) == 4
    done = time.perf_counter_ns()
    scores = {}
    for line in result.stdout.decode().splitlines():
        tag, *items = line.split()
        assert tag == "plan"
        mode, value, _, _, *choices = map(int, items)
        key = {0: "single", 1: "restart", 3: "pair"}[mode]
        assert len(choices) == 144 and 0 <= min(choices) <= max(choices) <= 5
        labels.setdefault(key, []).append(choices)
        scores.setdefault(key, []).append(value)
    assert set(labels) == (set(STATIC) if static else {"pair"})
    assert all(len(v) == N for v in labels.values())
    applied = masked(layer, labels["pair"])
    # The target residual r is defined before any following nonlinearity.
    # This independent convolution verifies every chosen output row.
    diff = F.conv2d(x.double(), (applied-layer.weight).double(), padding=1)
    if residual is not None:
        diff += residual
    measured = diff.square().mean(dim=(0, 2, 3)).numpy()
    fitted = np.array(scores["pair"])/SCALE + constants
    deviation = float(np.max(np.abs(fitted-measured)))
    assert deviation < (2*144+144*143//2)/(2*SCALE)+1e-10
    compact = {key: ["".join(map(str, row)) for row in choices] for key, choices in labels.items()}
    record = dict(shape=list(x.shape), measurement_ns=captured-started,
                  encoding_ns=packed-captured, process_ns=done-packed,
                  input_sha256=hashlib.sha256(body).hexdigest(),
                  baseline=float(np.mean(energy)), selected=float(measured.mean()),
                  max_discrepancy=deviation, labels=compact)
    return applied, record


def calibrate(program, decoder, latent, block_type, mode):
    dense, current = latent, latent
    rows = []
    for layer in decoder:
        if not isinstance(layer, block_type):
            dense = layer(dense)
            current = dense if mode == "static" else layer(current)
            continue
        assert layer.pool is None and isinstance(layer.skip, torch.nn.Identity)
        skip0, skip1 = dense, current
        for pos, part in enumerate(layer.conv):
            if isinstance(part, torch.nn.ReLU):
                dense, current = part(dense), part(current)
                continue
            assert isinstance(part, torch.nn.Conv2d) and pos in (0, 2, 4)
            residual = None
            if mode in ("target", "residual"):
                residual = F.conv2d(current.double()-dense.double(), part.weight.double(), padding=1)
                if pos == 4 and mode == "residual":
                    residual += skip1.double()-skip0.double()
            w, data = predict(program, part, current, residual, mode == "static")
            rows.append(data)
            dense = part(dense)
            current = dense if mode == "static" else F.conv2d(current, w, part.bias, padding=1)
        dense = layer.fuse(dense+skip0)
        current = layer.fuse(current+skip1)
    assert len(rows) == 30
    return rows, current


def build(decoder, records, block_type, name):
    cloned = copy.deepcopy(decoder)
    rows = iter(records["static"] if name in STATIC else records[name])
    key = name if name in STATIC else "pair"
    replaced = 0
    for block in cloned:
        if not isinstance(block, block_type):
            continue
        for part in block.conv:
            if isinstance(part, torch.nn.Conv2d):
                labels = [list(map(int, row)) for row in next(rows)["labels"][key]]
                part.weight.copy_(masked(part, labels))
                replaced += part.weight.numel()
    assert replaced == 30*N*N*9 and next(rows, None) is None
    return cloned


def evaluate(net, networks, images, dest, files):
    outputs = {key: dict(raw=[], visible=[], reconstruction=[]) for key in networks}
    for i in range(0, len(files), 4):
        names = " ".join(path.name for path in files[i:i+4])
        batch = inputs(images, names)
        latent = net.encoder(batch)
        ref = net.decoder(latent)
        for key, decoder in networks.items():
            value = decoder(latent)
            assert torch.isfinite(value).all()
            errors = dict(raw=value-ref, visible=value.clamp(0, 1)-ref.clamp(0, 1),
                          reconstruction=value.clamp(0, 1)-batch)
            for metric, err in errors.items():
                outputs[key][metric].extend(err.double().square().mean(dim=(1, 2, 3)).tolist())
    for key, row in outputs.items():
        row["means"] = {metric: float(np.mean(row[metric])) for metric in row}
        row["versus"] = {ref: comparison(row["visible"], outputs[ref]["visible"])
                         for ref in networks if ref != key}
        print(key, row["means"], flush=True)
    (dest/"validation.json").write_text(json.dumps(outputs)+"\n")


@torch.inference_mode()
def main(program, models, root, images, dest):
    known = json.loads((root/"2026-12-27-pbqp-sat/capture/manifest.json").read_text())
    for path in models.iterdir():
        if path.is_file():
            assert hashlib.sha256(path.read_bytes()).hexdigest() == known[path.name]
    sys.path.insert(0, str(models.resolve()))
    from taesd import TAESD, Block

    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    dest.mkdir(exist_ok=True)
    net = TAESD(str(models/"taesd3_encoder.pth"), str(models/"taesd3_decoder.pth")).eval()
    latent = net.encoder(inputs(models, CALIBRATION))
    records, checks = {}, {}
    for mode in ("static", *SEQUENTIAL):
        start = time.perf_counter()
        records[mode], checks[mode] = calibrate(program.resolve(), net.decoder, latent, Block, mode)
        print(mode, time.perf_counter()-start, flush=True)
        with gzip.GzipFile(dest/(mode+".json.gz"), "wb", mtime=0) as f:
            f.write(json.dumps(records[mode]).encode())
    networks = {key: build(net.decoder, records, Block, key) for key in (*STATIC, *SEQUENTIAL)}
    for key in SEQUENTIAL:
        torch.testing.assert_close(networks[key](latent), checks[key], atol=0, rtol=0)
    files = sorted(images.glob("*.jpg"))
    assert len(files) == 100
    ids = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    assert ids == json.loads((root/"2026-12-27-pbqp-uniform/manifest.json").read_text())
    evaluate(net, networks, images, dest, files)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
