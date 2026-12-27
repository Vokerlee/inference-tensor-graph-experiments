"""Validate exact output interactions before and after the final RGB clamp."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from pbqp_channel_search import plans, solve
from pbqp_decoder import CALIBRATION, inputs


def quantized(x, bits):
    levels = (1 << bits) - 1
    grouped = x.view(len(x), 32, 2, *x.shape[2:])
    peak = grouped.amax(dim=(2, 3, 4), keepdim=True)
    scale = torch.where(peak > 0, peak/levels, 1.0)
    return (torch.round(grouped/scale).clamp(0, levels)*scale).view_as(x)


def readout(model, batch):
    layer = model.decoder[-1]
    assert isinstance(layer, torch.nn.Conv2d) and layer.groups == 1
    x = model.decoder[:-1](model.encoder(batch)).double().contiguous()
    assert x.shape[1] == 64 and x.min() >= 0
    w, bias = layer.weight.double(), layer.bias.double()

    def apply(tensor):
        return F.conv2d(tensor, w, bias, padding=1)
    fp = apply(x)
    low, high = quantized(x, 4), quantized(x, 8)
    base = apply(high) - fp

    def partial(delta, i):
        sl = slice(2*i, 2*i+2)
        return F.conv2d(delta[:, sl], w[:, sl], padding=1)

    delta = low-high
    effects = torch.stack([base] + [partial(delta, i) for i in range(32)])
    return x, fp, apply, high, low, effects, partial


def calibrate(model, root):
    x, _, _, high, low, effects, partial = readout(model, inputs(root, CALIBRATION))
    flat = effects.flatten(1)
    gram = (flat @ flat.T / flat.shape[1]).numpy()
    # Additive baseline from isolated error energies without interactions
    # with the other channel pairs in the eight-bit reference.
    high_error = high-x
    low_error = low-x
    group = [float(partial(low_error, i).square().mean()-partial(high_error, i).square().mean())
             for i in range(32)]
    return gram, group


def observe(model, batch, selections):
    _, fp, apply, high, low, effects, _ = readout(model, batch)
    cache = {}
    for sites in sorted({tuple(v) for group in selections.values() for v in group.values()}):
        mask = torch.zeros(32, dtype=torch.bool)
        mask[list(sites)] = True
        x = torch.where(mask.repeat_interleave(2).view(1, 64, 1, 1), low, high)
        out = apply(x)
        composed = effects[0]+effects[1:][mask].sum(dim=0)
        diff = (composed-(out-fp)).abs().max().item()
        assert diff < 1e-10
        raw = (out-fp).flatten(1).square().mean(dim=1)
        visible = (out.clamp(0, 1)-fp.clamp(0, 1)).flatten(1).square().mean(dim=1)
        cache[sites] = dict(raw=raw.tolist(), visible=visible.tolist(), check=diff)
    return cache


def assess(model, root, names, selected):
    results = {b: {k: dict(sites=p, raw=[], visible=[], check=0) for k, p in group.items()}
               for b, group in selected.items()}
    for start in range(0, len(names), 4):
        rows = observe(model, inputs(root, " ".join(names[start:start+4])), selected)
        for group in results.values():
            for record in group.values():
                new = rows[tuple(record["sites"])]
                record["check"] = max(record["check"], new["check"])
                for key in ("raw", "visible"):
                    record[key].extend(new[key])
    for group in results.values():
        for row in group.values():
            row["mse"] = float(np.mean(row["visible"]))
            row["raw_mse"] = float(np.mean(row["raw"]))
            paired = np.array(group["exact"]["visible"]), np.array(row["visible"])
            a, b = paired
            ix = np.random.default_rng(814).integers(0, len(names), size=(5000, len(names)))
            reduction = 1-a[ix].sum(axis=1)/b[ix].sum(axis=1)
            row["exact_relative_to_this"] = dict(
                reduction=float(1-a.sum()/b.sum()), interval=np.quantile(reduction, [.025, .975]).tolist(),
                wins=int(sum(a < b)), losses=int(sum(a > b)))
    return results


@torch.inference_mode()
def main(args):
    sys.path.insert(0, str(args.root.resolve()))
    from taesd import TAESD

    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    args.out.mkdir(exist_ok=True)
    records, decoders, decisions = {}, {}, {}
    for name in ("taesd", "taesdxl"):
        model = TAESD(str(args.root / f"{name}_encoder.pth"),
                      str(args.root / f"{name}_decoder.pth")).eval()
        gram, group = calibrate(model, args.root)
        frontier, q = solve(args.program, gram)
        selected = {b: plans(group, frontier, q, b) for b in (8, 16, 24)}
        calibration = assess(model, args.root, CALIBRATION.split(), selected)
        for plans_b in calibration.values():
            for row in plans_b.values():
                ids = [0] + [1+i for i in row["sites"]]
                predicted = float(gram[np.ix_(ids, ids)].sum())
                assert abs(row["raw_mse"] - predicted) < 1e-13
        records[name] = dict(gram=gram.tolist(), isolated=group, frontier=frontier, calibration=calibration)
        decoders[name], decisions[name] = model, selected
    # No test input contributes to either model's decisions.
    names = sorted(p.name for p in args.test.glob("*.jpg"))
    assert len(names) == 100
    for name, record in records.items():
        record["test"] = assess(decoders[name], args.test, names, decisions[name])
        (args.out / f"{name}.json").write_text(json.dumps(record)+"\n")
    hashes = {p: hashlib.sha256((args.test/p).read_bytes()).hexdigest() for p in names}
    (args.out / "test.json").write_text(json.dumps(hashes, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program")
    for option in ("root", "test", "out"):
        parser.add_argument(option, type=Path)
    main(parser.parse_args())
