"""Test residual compensation and analytic bias elimination at constant storage."""

import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from pbqp_codecs import activation, kernels
from pbqp_decoder import CALIBRATION, inputs
from pbqp_filter_runtime import configure
from pbqp_mask_flow import moments
from pbqp_packet import SIZE, load_packet, topology, write_packet
from pbqp_packet_eval import calibrate, native_reader
from pbqp_quartet import fit
from pbqp_quartet_codec import decode, encode, initialize
from pbqp_quartet_quality import evaluate


def average_patches(x):
    # Include the same zero-padded samples, in tap-major order, as moments().
    total = torch.zeros(576, dtype=torch.float64)
    for image in x.double().split(1):
        block = F.unfold(image, kernel_size=3, padding=1).reshape(64, 9, -1)
        total += block.sum(dim=2).T.reshape(-1)
    n, _, h, w = x.shape
    return (total/(n*h*w)).numpy()


def centered_fit(program, layer, dense, current, delta, pos, domain, sweeps, solver):
    if layer.bias is None:
        return fit(program, layer, dense, current, delta, pos, domain, sweeps, solver)
    initial, steps = initialize(layer.weight, domain)
    x = activation(current, pos != 0)
    target = F.conv2d(dense.double(), layer.weight.double(), padding=1)
    if pos == 4:
        target -= delta
    gram, cross, energy = moments(x, target)
    mu = average_patches(x)
    mean = target.mean(dim=(0, 2, 3)).numpy()
    gram = (gram+gram.T)*.5 - np.outer(mu, mu)
    # A constant patch column may pick up roundoff at zero.
    diagonal = np.diag(gram)
    assert diagonal.min() >= -1e-10
    np.fill_diagonal(gram, np.maximum(diagonal, 0))
    cross -= np.outer(mean, mu)
    energy -= mean*mean
    code, report = solver(program, domain, steps, initial, gram, cross, sweeps)
    data = encode(code, steps, domain)
    bank = decode(data, domain)
    assert torch.equal(bank, kernels(code*steps.float()))

    def loss(v):
        return np.sum((v@gram-2*cross)*v, axis=1)+energy

    w = (code.double()*steps.double()).flatten(1).numpy()
    before = loss((initial.double()*steps.double()).flatten(1).numpy())
    after = loss(w)
    assert np.all(after <= before+1e-10)
    offset = torch.from_numpy(mean-w@mu)
    prediction = F.conv2d(x.double(), bank.double(), padding=1)
    direct = (prediction+offset[None, :, None, None]-target).square().mean(dim=(0, 2, 3))
    discrepancy = float(np.max(np.abs(direct.numpy()-after)))
    assert discrepancy < 1e-9, discrepancy
    original = layer.bias.clone()
    layer.bias.copy_(original.double()+offset)
    stored = (layer.bias.double()-original.double())[None, :, None, None]
    stored_mse = float((prediction+stored-target).square().mean())
    assert abs(stored_mse-after.mean()) < 1e-9
    report.update(before=float(before.mean()), after=stored_mse, discrepancy=discrepancy,
                  mean_shift=float(offset.abs().mean()), max_shift=float(offset.abs().max()))
    return bank, report, data


def post_fit(program, layer, dense, current, delta, pos, domain, sweeps, solver):
    """Fit codes first and only then subtract their measured output bias."""
    bank, report, data = fit(program, layer, dense, current, delta, pos, domain, sweeps, solver)
    if layer.bias is not None:
        x = activation(current, pos != 0)
        target = F.conv2d(dense.double(), layer.weight.double(), padding=1)
        if pos == 4:
            target -= delta
        error = target-F.conv2d(x.double(), bank.double(), padding=1)
        before = float(error.square().mean())
        old = layer.bias.clone()
        layer.bias.copy_(old.double()+error.mean(dim=(0, 2, 3)))
        actual = (layer.bias.double()-old.double())[None, :, None, None]
        after = float((error-actual).square().mean())
        assert after <= before+1e-10
        report.update(before_offset=before, after_offset=after)
    return bank, report, data


class Policy:
    def __init__(self, correct_skip, eliminate_bias=False, *, objective=None):
        self.correct = correct_skip
        self.fit = objective or (centered_fit if eliminate_bias else fit)
        self.biases = []

    def __call__(self, program, layer, dense, current, delta, pos, *args):
        if pos == 4 and not self.correct:
            delta = torch.zeros_like(delta)
        result = self.fit(program, layer, dense, current, delta, pos, *args)
        if layer.bias is not None:
            self.biases.append(layer.bias.clone())
        return result

    def write(self, path, model, domain, decoder, block, packets):
        tensors = [parent[k].bias for parent, k, mode in topology(decoder, block)
                   if mode is not None and parent[k].bias is not None]
        originals = [t.clone() for t in tensors]
        assert len(tensors) == len(self.biases) == 30
        try:
            for dest, bias in zip(tensors, self.biases, strict=True):
                dest.copy_(bias)
            write_packet(path, model, domain, decoder, block, packets)
        finally:
            for dest, old in zip(tensors, originals, strict=True):
                dest.copy_(old)


@torch.inference_mode()
def main(models, root, images, dest, name, suite="target"):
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
    net = taesd.TAESD(str(models/f"{name}_encoder.pth"), str(models/f"{name}_decoder.pth")).eval()
    z = net.encoder(inputs(models, CALIBRATION))
    factory = native_reader(configure("packet"))
    plans = {}
    if suite == "target":
        recipes = (("local", False, fit, 6), ("skip", True, fit, 6),
                   ("center", True, centered_fit, 6))
    elif suite == "bias":
        recipes = (("offset", True, post_fit, 0), ("post", True, post_fit, 6),
                   ("center", True, centered_fit, 6))
    else:
        raise ValueError(suite)
    for domain in ("dense", "sparse", "hybrid"):
        for key, skip, objective, sweeps in recipes:
            tag = f"{domain}_{key}"
            policy = Policy(skip, objective=objective)
            start = time.perf_counter()
            packets, rows, expected = calibrate(net, z, taesd.Block, domain, sweeps, policy)
            path = dest/(tag+".bin")
            policy.write(path, name, domain, net.decoder, taesd.Block, packets)
            assert path.stat().st_size == SIZE
            assert torch.equal(load_packet(path, taesd, name)(z), expected)
            info = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), bytes=SIZE,
                        layers=rows, seconds=time.perf_counter()-start)
            (dest/(tag+".json")).write_text(json.dumps(info)+"\n")
            plans[tag] = load_packet(path, taesd, name, factory)
            print(tag, info["seconds"], flush=True)
    files = sorted(images.glob("*.jpg"))
    ids = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    assert ids == json.loads((root/"2026-12-27-pbqp-prune/test/test.json").read_text())
    torch.set_num_threads(1)
    for model in (net.decoder, *plans.values()):
        model.to(memory_format=torch.channels_last)
    evaluate(net, plans, images, dest, files)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:5]), *sys.argv[5:])
