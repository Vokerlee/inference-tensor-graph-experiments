"""Evaluate mask-only PBQP across the output convolutions of four decoders."""

import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from pbqp_capture import NAMES
from pbqp_decoder import CALIBRATION, inputs
from pbqp_prune import DROP, solve
from pbqp_uniform import contrast


def readout(net):
    # TAEQI2_1 has a final 2x pixel shuffle. Its four phases per output
    # channel are distinct PBQP rows and remain separate until scoring.
    return -2 if isinstance(net.decoder[-1], torch.nn.PixelShuffle) else -1


def feature(net, batch):
    if net.image_channels == 4:
        batch = torch.cat((batch, torch.ones_like(batch[:, :1])), dim=1)
    y = net.encoder(batch)
    layer = net.decoder[readout(net)]
    assert isinstance(layer, torch.nn.Conv2d) and layer.groups == 1
    assert layer.kernel_size == (3, 3) and layer.padding == (1, 1)
    assert layer.stride == layer.dilation == (1, 1) and layer.in_channels == 64
    return net.decoder[:readout(net)](y).double().contiguous()


def moment(x):
    channels = x.shape[1]
    columns = 9*channels
    result = torch.zeros((columns, columns), dtype=torch.float64)
    for image in x.split(1):
        # The reduction dimension is (tap, input channel), so each quartet
        # refers to adjacent channels at a fixed spatial tap.
        patch = F.unfold(image, kernel_size=3, padding=1)
        packed = patch.reshape(channels, 9, -1).transpose(0, 1).reshape(columns, -1)
        result += packed @ packed.T
    return (result/(len(x)*x.shape[2]*x.shape[3])).numpy()


def masks(layer, rows):
    reference = layer.weight.double().permute(0, 2, 3, 1).contiguous()
    plans = {}
    for key in rows[0]["plans"]:
        labels = np.array([row["plans"][key]["labels"] for row in rows])
        drop = torch.from_numpy(DROP[labels])
        assert (drop.sum(dim=-1) == 2).all()
        w = reference*(1-drop.view_as(reference))
        plans[key] = w.permute(0, 3, 1, 2).contiguous()
    return plans


def outputs(x, layer, plans):
    def forward(w):
        return F.conv2d(x, w, layer.bias.double(), padding=1)
    fp = forward(layer.weight.double())
    for key, w in plans.items():
        out = forward(w)
        raw = (out-fp).square().mean(dim=(2, 3))
        clipped = (out.clamp(0, 1)-fp.clamp(0, 1)).square().mean(dim=(2, 3))
        yield key, raw, clipped


def optimize(net, batch):
    x = feature(net, batch)
    layer = net.decoder[readout(net)]
    start = time.perf_counter_ns()
    gram = moment(x)
    elapsed = time.perf_counter_ns()-start
    weights = layer.weight.double().permute(0, 2, 3, 1).flatten(1).numpy()
    rows = [solve(gram, w) for w in weights]
    for key, raw, _ in outputs(x, layer, masks(layer, rows)):
        costs = [row["plans"][key]["cost"] for row in rows]
        np.testing.assert_allclose(raw.mean(0).numpy(), costs, rtol=1e-8, atol=1e-11)
    return dict(shape=list(x.shape), channels=len(rows), gram_ns=elapsed, rows=rows)


def evaluate(net, data, images, files, compare=contrast):
    layer = net.decoder[readout(net)]
    plans = masks(layer, data["rows"])
    results = {key: dict(raw=[], visible=[], rgb=[]) for key in plans}
    for start in range(0, len(files), 4):
        names = " ".join(path.name for path in files[start:start+4])
        x = feature(net, inputs(images, names))
        for key, raw, clipped in outputs(x, layer, plans):
            # A pixel shuffle permutes values without changing their squares.
            # Average its four equally sized phases for each RGB(A) channel.
            if readout(net) == -2:
                assert net.decoder[-1].upscale_factor == 2
                clipped = clipped.reshape(len(x), net.image_channels, 4).mean(dim=2)
            row = results[key]
            row["raw"].extend(raw.mean(1).tolist())
            row["visible"].extend(clipped.mean(1).tolist())
            row["rgb"].extend(clipped[:, :3].mean(1).tolist())
    for row in results.values():
        for metric in ("raw", "visible", "rgb"):
            row[metric+"_mse"] = float(np.mean(row[metric]))
            row[metric+"_pair_gain"] = compare(results["pair"][metric], row[metric])
    data["results"] = results


@torch.inference_mode()
def main(models, root, images, dest):
    sys.path.insert(0, str(models.resolve()))
    from taesd import TAESD

    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    dest.mkdir(exist_ok=True)
    capture = root / "2026-12-27-pbqp-sat/capture"
    known = json.loads((capture / "manifest.json").read_text())
    for path in models.iterdir():
        if path.is_file():
            assert hashlib.sha256(path.read_bytes()).hexdigest() == known[path.name]

    def network(name):
        return TAESD(str(models / f"{name}_encoder.pth"), str(models / f"{name}_decoder.pth")).eval()

    batch = inputs(models, CALIBRATION)
    selected = {}
    for name in NAMES:
        selected[name] = optimize(network(name), batch)
        print(name, "frozen", selected[name]["channels"], flush=True)
    files = sorted(images.glob("*.jpg"))
    assert len(files) == 100
    ids = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    assert ids == json.loads((root / "2026-12-27-pbqp-uniform/manifest.json").read_text())
    for name, spec in selected.items():
        evaluate(network(name), spec, images, files)
        print(name, {k: v["visible_mse"] for k, v in spec["results"].items()}, flush=True)
        (dest / f"{name}.json").write_text(json.dumps(spec)+"\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
