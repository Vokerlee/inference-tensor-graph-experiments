"""Audit one-pass U4 line records on two fixed image decoders."""

import hashlib
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

CALIBRATION = "aloeL.jpg apple.jpg basketball1.png box.png building.jpg butterfly.jpg fruits.jpg graf1.png"
HELD_OUT = "baboon.jpg board.jpg smarties.png cards.png home.jpg leuvenA.jpg messi5.jpg orange.jpg rubberwhale1.png squirrel_cls.jpg"
MODES = ("reference", "global_pow2", "global_peak", "site", "double", "window")


def image(path):
    with Image.open(path) as source:
        rgb = ImageOps.fit(source.convert("RGB"), (128, 128), method=Image.Resampling.BICUBIC)
        return torch.frombuffer(bytearray(rgb.tobytes()), dtype=torch.uint8).reshape(
            1, 128, 128, 3).permute(0, 3, 1, 2).contiguous().float() / 255


def shifts(x):
    peak = x.amax(1, keepdim=True)
    e = torch.ceil(torch.log2((peak.double() / 15).clamp_min(2.0**-120))).float()
    s = 2.0**e
    assert e.max() <= 120 and (peak <= 15 * s).all()
    assert ((peak == 0) | (peak > 7.5 * s)).all()
    return e, s


def odd(k):
    return k // (k & -k).clamp_min(1)


def records(t):
    # The boundary index counts half-integer and integer thresholds.
    z = 2 * t
    k = z.short()
    boundary = k - ((z == k) & (odd(k) % 4 == 1)).short()
    native = t.round().short()
    flag = (t > native) | ((t == native) & (odd(native) % 4 == 3))
    assert torch.equal((2 * native - 1 + flag.short()).clamp_min(0), boundary)
    assert torch.equal((boundary + 1) >> 1, native)
    assert boundary.min() >= 0 and boundary.max() <= 30
    return boundary


def traffic(e, window):
    # At output row y read stored rows y-1 and y. A sliding register
    # supplies the union of columns j-1, j, j+1 from a single site read.
    low = -F.max_pool2d(-window, (1, 3), stride=1, padding=(0, 1))
    padded = F.pad(window, (1, 1), value=128)
    bins = torch.zeros(7, dtype=torch.long)
    for lag in (0, 1):
        site = e[:, :, :e.size(2) - lag]
        least = low[:, :, lag:] - site
        assert least.min() >= 0
        coarse = torch.zeros_like(least, dtype=torch.bool)
        for j in range(3):
            delta = padded[:, :, lag:, j:j + e.size(3)] - site
            coarse |= (delta >= 1) & (delta <= 4)
        # 0 fine only, 1 mixed, 2..5 least useful shift 1..4, 6 silent.
        group = torch.where(least == 0, coarse.long(), least.long().clamp_max(5) + 1)
        bins += torch.bincount(group.flatten(), minlength=7)
    count = e.numel()
    reads = int(bins.sum())
    assert reads == 2 * count - e.size(3)
    fixed = count * 328 + reads * 8

    def cost(planes):
        return fixed + 64 * sum(a * b for a, b in zip(bins.tolist(), planes, strict=True))

    return dict(writes=count, reads=reads, groups=bins.tolist(),
                full=fixed + reads * 320, gated=cost([5] * 6 + [0]),
                native=cost([4, 5, 5, 5, 5, 5, 0]),
                index=cost([5, 5, 4, 3, 2, 1, 0]),
                double=(count + reads) * 8 + (count + reads - int(bins[-1])) * 256)


def columns(x):
    return F.unfold(x, 3, padding=1).squeeze(0)


def quantize(x, mode, trace):
    assert x.size(0) == 1 and x.size(1) == 64 and x.min() >= 0
    if mode == "reference":
        return columns(x)
    e, s = shifts(x)
    if mode in ("global_pow2", "global_peak", "site"):
        if mode == "global_pow2":
            s = s.max()
        if mode == "global_peak":
            s = (x.max() / 15).clamp_min(2.0**-120)
        return columns((x / s).round() * s)
    target = F.max_pool2d(e, 3, stride=1, padding=1)
    step = (2.0**target).flatten()
    if mode == "double":
        return (columns((x / s).round() * s) / step).round() * step
    assert mode == "window"
    direct = (columns(x) / step).round()
    assert direct.max() <= 15
    trace.append(traffic(e, target))
    info = trace[-1]
    d = (target.flatten() - columns(e)).clamp(0, 5).short()
    encoded = columns(records(x / s).float()).short().view(64, 9, -1)
    # Padded values decode to zero at every shift, irrespective of tag.
    decoded = ((encoded >> d) + 1) >> 1
    assert torch.equal(decoded.view_as(direct), direct)
    repeated = (columns((x / s).round() * s) / step).round()
    info.update(operands=direct.numel(), mismatches=int((repeated != direct).sum()))
    return direct * step


class Convolution(torch.nn.Module):
    def __init__(self, source):
        super().__init__()
        self.source = source

    def forward(self, x):
        a = quantize(x, self.mode, self.trace)
        w = self.source.weight.flatten(1)
        y = w @ a + self.source.bias[:, None]
        return y.view_as(x)


def install(decoder, block_class):
    layers = []
    for block in decoder:
        if isinstance(block, block_class):
            for i in (2, 4):
                layer = block.conv[i]
                assert layer.weight.shape == (64, 64, 3, 3)
                assert layer.bias is not None and layer.groups == 1
                block.conv[i] = Convolution(layer)
                layers.append(block.conv[i])
    assert len(layers) == 20
    return layers


def errors(decoder, layers, latent, rgb, modes):
    results, trace = {}, []
    for mode in modes:
        for layer in layers:
            layer.mode, layer.trace = mode, trace
        output = decoder(latent.clone()).clamp(0, 1)
        if mode == "reference":
            reference = output
        if mode == "window":
            local = output
        results[mode] = dict(source=float((output - rgb).square().mean()),
                             fp32=float((output - reference).square().mean()))
        if mode == "double":
            repeated = output
    assert len(trace) == len(layers)
    result = dict(layers=trace, mse=results)
    if "double" in modes:
        result["double_vs_window"] = float((repeated - local).square().mean())
    return result


@torch.inference_mode()
def run(root, out):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    sys.path.insert(0, str(root.resolve()))
    from taesd import TAESD, Block

    out.mkdir(exist_ok=True)
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(root.iterdir()) if p.is_file()}
    (out / "inputs.json").write_text(json.dumps(hashes, indent=2) + "\n")
    for name in ("taesd", "taesdxl"):
        model = TAESD(str(root / f"{name}_encoder.pth"),
                      str(root / f"{name}_decoder.pth")).eval()
        layers = install(model.decoder, Block)
        cases = {}
        for file in CALIBRATION.split() + HELD_OUT.split():
            rgb = image(root / file)
            latent = model.encoder(rgb)
            modes = ("reference", "window") if file in CALIBRATION.split() else MODES
            cases[file] = errors(model.decoder, layers, latent, rgb, modes)
        summarize(name, cases, out)


def summarize(name, cases, out):
    layouts = ("native", "index")
    chosen = [min(layouts, key=lambda mode: sum(cases[f]["layers"][i][mode]
                                                for f in CALIBRATION.split()))
              for i in range(20)]
    rows = []
    for file in HELD_OUT.split():
        case = cases[file]
        layers = case["layers"]
        traffic_keys = ("full", "gated", "native", "index", "double", "operands", "mismatches")
        row = {key: sum(a[key] for a in layers) for key in traffic_keys}
        row["selected"] = 20 + sum(a[layout] for a, layout in zip(layers, chosen, strict=True))
        row["file"] = file
        rows.append(row)
    summary = dict(chosen=chosen, held_out=rows)
    for field in ("fp32", "source"):
        summary[field] = {
            mode: sum(cases[file]["mse"][mode][field] for file in HELD_OUT.split()) / len(rows)
            for mode in MODES
        }
    print(name, chosen, summary["fp32"], summary["source"], flush=True)
    (out / f"{name}.json").write_text(json.dumps(dict(summary=summary, cases=cases),
                                                separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    run(Path("inputs"), Path("out"))
