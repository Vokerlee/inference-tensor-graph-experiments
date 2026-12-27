"""Measure real A4/A6 perturbations at an all-A8 anchor, preserving site volumes."""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

from pbqp_decoder import CALIBRATION, inputs, quantizer
from pbqp_frontier import site_model


NAMES = ("taesd3", "taef1", "taeqi2_1", "taesana")


class Capture:
    def __init__(self, model, batch, block_type):
        if model.image_channels == 4:
            batch = torch.cat((batch, torch.ones_like(batch[:, :1])), dim=1)
        self.model = model
        self.latent = model.encoder(batch)
        self.sites = [(layer, i == 0) for block in model.decoder if isinstance(block, block_type)
                      for i, layer in enumerate(block.conv[::2])]
        self.shapes = []

        def observe(module, args):
            self.shapes.append(list(args[0].shape[1:]))

        handles = [m.register_forward_pre_hook(observe) for m, _ in self.sites]
        try:
            self.fp = model.decoder(self.latent).clamp(0, 1)
        finally:
            for h in handles:
                h.remove()
        assert len(self.shapes) == len(self.sites) and self.fp.shape == batch.shape

    def error(self, choices):
        handles = []
        try:
            for (layer, signed), bits in zip(self.sites, choices, strict=True):
                handles.append(layer.register_forward_pre_hook(quantizer(bits, signed)))
            predicted = self.model.decoder(self.latent).clamp(0, 1)
            return (predicted-self.fp).double().flatten(1)
        finally:
            for h in handles:
                h.remove()

    def gram(self):
        plan = [8] * len(self.sites)
        base = self.error(plan)
        vectors = [base]
        for bits in (4, 6):
            for i in range(len(self.sites)):
                plan[i] = bits
                vectors.append(self.error(plan)-base)
                plan[i] = 8
        values = torch.stack(vectors)
        by_image = values.transpose(0, 1)
        gram = by_image @ by_image.transpose(1, 2) / values.shape[2]
        return gram.numpy()


def survival(q, weights):
    pair = q + q.T
    result = []
    for weight in sorted(set(weights)):
        sites = [i for i, w in enumerate(weights) if w == weight]
        assert len(sites) <= 9
        all_bits = np.array(list(itertools.product((0, 1), repeat=len(sites))), dtype=np.int64)
        unconditional = np.ones(len(all_bits), dtype=bool)
        conditional = unconditional.copy()
        for a, b in itertools.permutations(range(len(sites)), 2):
            i, j = sites[a], sites[b]
            delta = pair[j]-pair[i]
            delta[[i, j]] = 0
            outside = delta.copy()
            outside[sites] = 0
            diff = q[j, j] - q[i, i]
            matching = (all_bits[:, a] == 1) & (all_bits[:, b] == 0)
            if diff + np.maximum(delta, 0).sum() < 0:
                unconditional &= ~matching
            high = diff + np.maximum(outside, 0).sum() + all_bits @ delta[sites]
            conditional &= ~(matching & (high < 0))
        assert not any(conditional & ~unconditional)
        assert set(all_bits[conditional].sum(axis=1)) == set(range(len(sites)+1))
        result.append(dict(weight=weight, size=len(sites), plain=int(unconditional.sum()),
                           conditioned=int(conditional.sum())))
    return result


@torch.inference_mode()
def main(root, dest):
    sys.path.insert(0, str(root.resolve()))
    from taesd import Block, TAESD

    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    dest.mkdir(exist_ok=True)
    batch = inputs(root, CALIBRATION)
    for name in NAMES:
        model = TAESD(str(root / f"{name}_encoder.pth"), str(root / f"{name}_decoder.pth")).eval()
        inputs_at_layers = Capture(model, batch, Block)
        start = time.perf_counter_ns()
        per_image = inputs_at_layers.gram()
        elapsed = time.perf_counter_ns() - start
        n = len(inputs_at_layers.sites)
        assert n == (48 if name == "taesana" else 30)
        assert np.isfinite(per_image).all() and per_image.shape == (8, 1+2*n, 1+2*n)
        gram = per_image.mean(axis=0)
        elements = [math.prod(size) for size in inputs_at_layers.shapes]
        unit = math.gcd(*elements)
        weights = [x//unit for x in elements]
        assert weights == sorted(weights)
        q = site_model(dict(gram=gram[:n+1, :n+1]))
        domains = survival(q, weights)
        record = dict(model=name, shapes=inputs_at_layers.shapes, weights=weights,
                      unit=unit, gram=gram.tolist(), domains=domains, profiles_ns=elapsed,
                      images=CALIBRATION.split(), channels=model.image_channels)
        print(name, domains, flush=True)
        (dest / f"{name}.json").write_text(json.dumps(record) + "\n")
        np.savez_compressed(dest / f"{name}.npz", grams=per_image)
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
              for p in root.iterdir() if p.is_file()}
    (dest / "manifest.json").write_text(json.dumps(hashes, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    main(args.root, args.dest)
