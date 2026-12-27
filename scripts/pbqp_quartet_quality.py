"""Paired image-level decoder fidelity and reconstruction controls."""

import json

import numpy as np
import torch
import torch.nn.functional as F

from pbqp_decoder import inputs
from pbqp_signed import comparison


def structure(a, b):
    # Mean channel SSIM over valid 11x11 windows, unit pixel range.
    t = torch.arange(-5, 6, dtype=torch.float64)
    k = torch.exp(-.5*(t/1.5).square())
    g = (k/k.sum()).float()
    window = torch.outer(g, g).expand(3, 1, 11, 11).contiguous()
    stacked = torch.cat((a, b, a*a, b*b, a*b))
    x, y, xx, yy, xy = F.conv2d(stacked, window, groups=3).chunk(5)
    luminance = (2*x*y+.01**2)/(x*x+y*y+.01**2)
    contrast = (2*(xy-x*y)+.03**2)/(xx+yy-x*x-y*y+.03**2)
    return (luminance*contrast).double().mean(dim=(1, 2, 3))


def evaluate(net, networks, images, dest, files):
    outputs = {key: dict(raw=[], visible=[], reconstruction=[], ssim=[], source_ssim=[])
               for key in ("fp32", *networks)}
    for i in range(0, len(files), 4):
        names = " ".join(path.name for path in files[i:i+4])
        batch = inputs(images, names)
        latent = net.encoder(batch)
        ref = net.decoder(latent)
        clipped = ref.clamp(0, 1)
        assert ref.shape == batch.shape
        for key, row in outputs.items():
            value = ref if key == "fp32" else networks[key](latent)
            assert torch.isfinite(value).all()
            result = value.clamp(0, 1)
            errors = dict(raw=value-ref, visible=result-clipped, reconstruction=result-batch)
            for metric, err in errors.items():
                row[metric].extend(err.double().square().mean(dim=(1, 2, 3)).tolist())
            row["ssim"].extend(structure(result, clipped).tolist())
            row["source_ssim"].extend(structure(result, batch).tolist())
    for key, row in outputs.items():
        row["means"] = {metric: float(np.mean(row[metric])) for metric in row}
        row["versus"] = {ref: comparison(row["visible"], outputs[ref]["visible"])
                         for ref in networks if ref != key}
        row["reconstruction_vs"] = {
            ref: comparison(row["reconstruction"], outputs[ref]["reconstruction"])
            for ref in outputs if ref != key
        }
        print(key, row["means"], flush=True)
    (dest/"test.json").write_text(json.dumps(outputs)+"\n")
