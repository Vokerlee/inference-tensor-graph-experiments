"""Execute frozen 12-bit plans using real byte products, including dynamic A8."""

import copy
import ctypes
import hashlib
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

from pbqp_codecs import activation
from pbqp_decoder import CALIBRATION, inputs
from pbqp_quartet import make_plan
from pbqp_quartet_codec import alphabet
from pbqp_signed import comparison


def configure(name):
    lib = ctypes.CDLL(str(Path(name+".so").resolve()))
    p, i = ctypes.c_void_p, ctypes.c_int
    lib.prepare.argtypes = [p, p, p]
    lib.execute.argtypes = [p, p, p, p, i, i, i, i, p, p, p]
    lib.prepare.restype = lib.execute.restype = i
    return lib


class Conv(torch.nn.Module):
    def __init__(self, src, table, lib, part, cached):
        super().__init__()
        self.lib = lib
        bias = part.layer.bias
        self.bias = torch.zeros(64) if bias is None else bias.contiguous().clone()
        self.zero = 0 if part.unsigned else 128
        self.table = table
        assert src.numel() == 14976 and src.is_contiguous()
        assert self.bias.shape == (64,)
        self.cache = None
        self.packet = None
        if cached:
            self.cache = torch.empty(41472, dtype=torch.uint8)
            assert lib.prepare(src.data_ptr(), table.data_ptr(), self.cache.data_ptr()) == 0
        else:
            self.packet = src

    def forward(self, x):
        x = x.contiguous(memory_format=torch.channels_last)
        n, c, h, w = x.shape
        assert c == 64 and x.dtype == torch.float32 and x.device.type == "cpu"
        scratch = torch.empty((h+2, w+2, 64), dtype=torch.uint8)
        out = torch.empty_like(x)
        cached = None if self.cache is None else self.cache.data_ptr()
        packet = None if self.packet is None else self.packet.data_ptr()
        status = self.lib.execute(packet, self.table.data_ptr(), cached, self.bias.data_ptr(),
                                  n, h, w, self.zero, x.data_ptr(), scratch.data_ptr(), out.data_ptr())
        if status:
            raise RuntimeError(f"integer convolution returned {status} for {tuple(x.shape)}")
        return out


def replace(model, block, packet, lib, cached):
    decoder = copy.deepcopy(model)
    table = torch.from_numpy(alphabet("hybrid")[0].astype(np.int8))
    assert table.shape == (3751, 4)
    i = 0
    for layer in decoder:
        if isinstance(layer, block):
            for pos in (0, 2, 4):
                layer.conv[pos] = Conv(packet[i], table, lib, layer.conv[pos], cached)
                i += 1
    assert i == 30
    return decoder


def validate(model, integer, block, latent):
    records = []
    hooks = []
    for layer, actual in zip(model, integer, strict=True):
        if not isinstance(layer, block):
            continue
        for pos in (0, 2, 4):
            def check(part, args, output, kernel=actual.conv[pos]):
                x, = args
                if part.unsigned:
                    assert x.min() >= 0
                candidate = kernel(x)
                dense = torch.nn.functional.conv2d(activation(x, part.unsigned).double(),
                                                   part.layer.weight.double(),
                                                   part.layer.bias.double(), padding=1)
                error = float((candidate.double()-dense).abs().max())
                assert error < 1e-4, error
                records.append(dict(shape=list(x.shape), error=error,
                                    vs_fp32=float((candidate-output).abs().max())))
            hooks.append(layer.conv[pos].register_forward_hook(check))
    model(latent)
    for hook in hooks:
        hook.remove()
    assert len(records) == 30
    return records


def time_decoders(plans, latents):
    rng = random.Random(303)
    times = {key: [] for key in plans}
    for i in range(-3, 24):
        x = latents[i % len(latents)]
        order = list(plans)
        rng.shuffle(order)
        for key in order:
            start = time.perf_counter_ns()
            result = plans[key](x)
            duration = time.perf_counter_ns()-start
            assert torch.isfinite(result).all()
            del result
            if i >= 0:
                times[key].append(duration)
    rng = np.random.default_rng(954)
    ix = rng.integers(0, 24, size=(5000, 24))
    summary = {}
    for key in plans:
        ratios = np.array(times[key])/np.array(times["packed"])
        summary[key] = dict(median_ms=float(np.median(times[key])/1e6),
                            ratio=float(np.median(ratios)),
                            interval=np.quantile(np.median(ratios[ix], axis=1), [.025, .975]).tolist())
    ratios = {}
    for control in ("fp32", "cached", "simulated", "avx2", "wide_cached", "int8"):
        for target in ("packed", "wide"):
            if target not in times or control not in times:
                continue
            ratio = np.array(times[control])/np.array(times[target])
            ratios[control+"_over_"+target] = dict(
                median=float(np.median(ratio)),
                interval=np.quantile(np.median(ratio[ix], axis=1), [.025, .975]).tolist())
    return dict(times_ns=times, summary=summary, ratios=ratios)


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
    stream = dest/"filters.bin"
    simulated, rows = make_plan(Path("solve").resolve(), net.decoder, latent,
                                Block, "hybrid", 6, stream)
    packet = torch.from_numpy(np.frombuffer(stream.read_bytes(), np.uint8).copy()).view(30, 14976)
    lib = configure("kernel")
    cached = replace(simulated, Block, packet, lib, True)
    packed = replace(simulated, Block, packet, lib, False)
    torch.set_num_threads(1)
    plans = {"fp32": net.decoder, "simulated": simulated, "cached": cached, "packed": packed}
    for mode in ("avx2", "wide"):
        if Path(mode+".so").is_file():
            backend = configure(mode)
            plans[mode] = replace(simulated, Block, packet, backend, False)
            plans[mode+"_cached"] = replace(simulated, Block, packet, backend, True)
    for plan in plans.values():
        plan.to(memory_format=torch.channels_last)
    x = latent[:1].contiguous(memory_format=torch.channels_last)
    checks = validate(simulated, packed, Block, x)
    for key, plan in plans.items():
        if key not in ("simulated", "fp32"):
            assert torch.equal(packed(x), plan(x))
    files = sorted(images.glob("*.jpg"))
    ids = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    assert ids == json.loads((root/"2026-12-27-pbqp-prune/test/test.json").read_text())
    timings = time_decoders(plans, [a.contiguous(memory_format=torch.channels_last)
                                    for a in latent.split(1)])
    (dest/"timing.json").write_text(json.dumps(timings)+"\n")
    (dest/"layers.json").write_text(json.dumps(dict(plan=rows, checks=checks))+"\n")
    errors = {k: [] for k in ("packed", "simulated", "between")}
    for i in range(0, len(files), 4):
        batch = inputs(images, " ".join(path.name for path in files[i:i+4]))
        z = net.encoder(batch).contiguous(memory_format=torch.channels_last)
        ref = net.decoder(z).clamp(0, 1)
        actual = packed(z).clamp(0, 1)
        target = simulated(z).clamp(0, 1)
        if i == 0:
            for key, plan in plans.items():
                if key not in ("simulated", "fp32"):
                    assert torch.equal(packed(z), plan(z))
        for key, delta in (("packed", actual-ref), ("simulated", target-ref), ("between", actual-target)):
            assert torch.isfinite(delta).all()
            errors[key].extend(delta.double().square().mean(dim=(1, 2, 3)).tolist())
    errors["means"] = {k: float(np.mean(v)) for k, v in errors.items()}
    errors["comparison"] = comparison(errors["packed"], errors["simulated"])
    (dest/"quality.json").write_text(json.dumps(errors)+"\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:5]), sys.argv[5])
