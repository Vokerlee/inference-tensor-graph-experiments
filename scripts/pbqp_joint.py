"""Paired-mask PBQP with and without the quantization error in the target."""

import copy
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F

from pbqp_codecs import activation, grouped, kernels, pack, quantize, support, unpack
from pbqp_decoder import CALIBRATION, inputs
from pbqp_mask_flow import evaluate, predict


def fit(program, layer, dense, current, skip_delta, pos, policy, seed):
    # All policies use one binary16 scale per output channel and kernel tap.
    w = layer.weight
    keep = None
    fit_log = {}
    if policy in ("prune_first", "refit_peak", "wanda"):
        key = "wanda" if policy == "wanda" else "pair"
        keep = support(seed["labels"][key])
    training = kernels(grouped(w)*keep) if policy == "refit_peak" else w
    code, scale = quantize(training, 3 if policy == "dense3" else 4)
    bank = kernels(code*scale.float())
    propagated = policy == "propagate"
    x = activation(current if propagated else dense, pos != 0)
    if policy in ("round_first", "joint", "propagate"):
        residual = None
        if policy != "round_first":
            residual = F.conv2d(x.double(), bank.double(), padding=1)
            residual -= F.conv2d(dense.double(), w.double(), padding=1)
            if propagated and pos == 4:
                residual += skip_delta
        q = copy.deepcopy(layer)
        q.weight.copy_(bank)
        _, fit_log = predict(program, q, x, residual, False)
        keep = support(fit_log["labels"]["pair"])
    if policy != "dense4":
        data = pack(code, scale, keep)
        expected = bank if keep is None else kernels(grouped(bank)*keep)
        bank = unpack(data, keep is not None)
        assert torch.equal(expected, bank)
        fit_log["sha256"] = hashlib.sha256(data).hexdigest()
        fit_log["bytes"] = len(data)
    return bank, fit_log


class Compressed(torch.nn.Module):
    def __init__(self, layer, bank, unsigned):
        super().__init__()
        self.layer = layer
        self.layer.weight.copy_(bank)
        self.unsigned = unsigned

    def forward(self, x):
        return self.layer(activation(x, self.unsigned))


def make_plan(program, decoder, latent, block_type, policy, seeds):
    dense, current = latent, latent
    rows = []
    network = copy.deepcopy(decoder)
    for layer, new in zip(decoder, network, strict=True):
        if not isinstance(layer, block_type):
            dense, current = layer(dense), new(current)
            continue
        assert layer.pool is None and isinstance(layer.skip, torch.nn.Identity)
        skip0, skip1 = dense, current
        skip_delta = skip1.double()-skip0.double()
        for pos, part in enumerate(layer.conv):
            if isinstance(part, torch.nn.ReLU):
                dense, current = part(dense), part(current)
                continue
            assert isinstance(part, torch.nn.Conv2d) and pos in (0, 2, 4)
            bank, row = fit(program, part, dense, current, skip_delta, pos, policy, seeds[len(rows)])
            rows.append(row)
            new.conv[pos] = Compressed(new.conv[pos], bank, pos != 0)
            dense, current = part(dense), new.conv[pos](current)
        dense = layer.fuse(dense+skip0)
        current = new.fuse(current+skip1)
    assert len(rows) == 30
    if policy != "dense4":
        assert sum(r["bytes"] for r in rows) == 449280
    torch.testing.assert_close(network(latent), current, atol=0, rtol=0)
    return network, rows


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
    with gzip.open(root/"2026-12-27-pbqp-mask-flow/static.json.gz") as f:
        seeds = json.load(f)
    networks, times = {}, {}
    for mode in ("dense3", "dense4", "wanda", "prune_first", "refit_peak",
                 "round_first", "joint", "propagate"):
        start = time.perf_counter()
        networks[mode], rows = make_plan(program.resolve(), net.decoder, latent, Block, mode, seeds)
        times[mode] = time.perf_counter()-start
        print(mode, times[mode], flush=True)
        with gzip.GzipFile(dest/(mode+".json.gz"), "wb", mtime=0) as f:
            f.write(json.dumps(rows).encode())
    (dest/"setup_seconds.json").write_text(json.dumps(times)+"\n")
    files = sorted(images.glob("*.jpg"))
    assert len(files) == 100
    ids = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    assert ids == json.loads((root/"2026-12-27-pbqp-uniform/manifest.json").read_text())
    evaluate(net, networks, images, dest, files)
    dense_mse = []
    for i in range(0, len(files), 4):
        x = inputs(images, " ".join(path.name for path in files[i:i+4]))
        y = net.decoder(net.encoder(x)).clamp(0, 1)
        dense_mse.extend((y-x).double().square().mean(dim=(1, 2, 3)).tolist())
    (dest/"reference_mse.json").write_text(json.dumps(dense_mse)+"\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
