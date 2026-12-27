"""One-thread deployment controls with the same dynamic activation quantizer."""

import copy
import ctypes
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from pbqp_codecs import activation
from pbqp_decoder import CALIBRATION, inputs
from pbqp_filter_runtime import configure, replace, time_decoders
from pbqp_quartet import make_plan
from pbqp_signed import comparison


class OneDNN(torch.nn.Module):
    def __init__(self, layer, signed, shape, lib, limit, exact=None):
        super().__init__()
        self.zero = 128 if signed else 0
        self.lib = lib
        self.bias = layer.bias.clone() if layer.bias is not None else None
        self.zp = torch.zeros(64, dtype=torch.int32)
        if exact is None:
            self.scale = (layer.weight.abs().amax(dim=(1, 2, 3))/limit).clamp_min(2**-24)
            raw = layer.weight/self.scale[:, None, None, None]
            w = raw.round().clamp(-limit, limit).to(torch.int8)
        else:
            self.scale, w = exact
            assert w.dtype == torch.int8 and int(w.int().abs().max()) <= limit
            assert torch.equal(self.scale[:, None, None, None]*w, layer.weight)
        self.weight = torch.ops.onednn.qconv_prepack(w, self.scale, 1., self.zero,
                                                      [1, 1], [1, 1], [1, 1], 1, shape)

    def forward(self, x):
        x = x.contiguous(memory_format=torch.channels_last)
        n, c, h, w = x.shape
        assert n == 1 and c == 64 and x.dtype == torch.float32 and x.device.type == "cpu"
        q = torch.empty_like(x, dtype=torch.uint8)
        scale = self.lib.quantize_input(x.data_ptr(), q.data_ptr(), h, w, self.zero)
        return torch.ops.onednn.qconv2d_pointwise(
            q, scale, self.zero, self.weight, self.scale, self.zp, self.bias,
            [1, 1], [1, 1], [1, 1], 1, 1., 0, torch.float32, "none", [], None)


def convert(model, block, latent, lib, limit):
    net = copy.deepcopy(model)
    checks, hooks = [], []
    lib.quantize_input.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                                   ctypes.c_int, ctypes.c_int]
    lib.quantize_input.restype = ctypes.c_float

    def capture(branch, pos):
        def validate(layer, args, output):
            x, = args
            op = OneDNN(layer, pos == 0, list(x.shape), lib, limit)
            scales = op.scale[:, None, None, None].double()
            quant = (layer.weight/op.scale[:, None, None, None]).round().clamp(-limit, limit)
            w = quant.double()*scales
            errors = []
            for factor in (1., .375):
                data = x*factor
                target = torch.nn.functional.conv2d(activation(data, pos != 0).double(),
                                                     w, layer.bias.double(), padding=1)
                result = op(data)
                errors.append(float((target-result.double()).abs().max()))
            assert max(errors) < 1e-4, (limit, len(checks), errors)
            checks.append(errors)
            branch.conv[pos] = op
        return validate

    for layer, branch in zip(model, net, strict=True):
        if isinstance(layer, block):
            for pos in (0, 2, 4):
                hooks.append(layer.conv[pos].register_forward_hook(capture(branch, pos)))
    model(latent)
    for hook in hooks:
        hook.remove()
    assert len(checks) == 30
    return net, checks


@torch.inference_mode()
def main(models, root, images, dest, checkpoint):
    known = json.loads((root/"2026-12-27-pbqp-sat/capture/manifest.json").read_text())
    for path in models.iterdir():
        if path.is_file():
            assert hashlib.sha256(path.read_bytes()).hexdigest() == known[path.name]
    sys.path.insert(0, str(models.resolve()))
    from taesd import TAESD, Block

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    dest.mkdir(exist_ok=True)
    net = TAESD(str(models/f"{checkpoint}_encoder.pth"), str(models/f"{checkpoint}_decoder.pth")).eval()
    latent = net.encoder(inputs(models, CALIBRATION))
    x = latent[:1].contiguous(memory_format=torch.channels_last)
    lib = configure("kernel")
    torch.set_num_threads(1)
    # On hosts without byte dot products a pair may saturate before
    # widening. Limit its magnitude to 2 * 255 * 63 on these hosts.
    flags = set(Path("/proc/cpuinfo").read_text().split())
    limit = 127 if "avx512_vnni" in flags or "avx_vnni" in flags else 63
    print(f"oneDNN signed weight limit {limit}", flush=True)
    native, checks = convert(net.decoder, Block, x, lib, limit)
    torch.set_num_threads(4)
    stream = dest/"filters.bin"
    simulator, rows = make_plan(Path("solve").resolve(), net.decoder, latent,
                                Block, "hybrid", 6, stream)
    packet = torch.from_numpy(np.frombuffer(stream.read_bytes(), np.uint8).copy()).view(30, 14976)
    packed = replace(simulator, Block, packet, lib, False)
    torch.set_num_threads(1)
    plans = {"fp32": net.decoder, "int8": native, "packed": packed}
    if Path("wide.so").is_file():
        wide = configure("wide")
        plans["wide"] = replace(simulator, Block, packet, wide, False)
    for plan in plans.values():
        plan.to(memory_format=torch.channels_last)
    if "wide" in plans:
        assert torch.equal(packed(x), plans["wide"](x))
    report = time_decoders(plans, [a.contiguous(memory_format=torch.channels_last)
                                   for a in latent.split(1)])
    report["oneDNN"] = checks
    report["weight_limit"] = limit
    report["filter_hashes"] = [r["sha256"] for r in rows]
    (dest/"timing.json").write_text(json.dumps(report)+"\n")
    files = sorted(images.glob("*.jpg"))
    ids = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    assert ids == json.loads((root/"2026-12-27-pbqp-prune/test/test.json").read_text())
    errors = {"int8": [], "packed": []}
    for path in files:
        z = net.encoder(inputs(images, path.name)).contiguous(memory_format=torch.channels_last)
        ref = net.decoder(z).clamp(0, 1)
        for key in errors:
            value = plans[key](z).clamp(0, 1)
            assert torch.isfinite(value).all()
            errors[key].append(float((ref-value).double().square().mean()))
    errors["means"] = {k:float(np.mean(v)) for k, v in errors.items()}
    errors["comparison"] = comparison(errors["packed"], errors["int8"])
    (dest/"quality.json").write_text(json.dumps(errors)+"\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:5]), sys.argv[5])
