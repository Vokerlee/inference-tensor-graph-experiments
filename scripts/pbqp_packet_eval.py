"""Fit and check all 35 convolutions of a standalone decoder weight file."""

import copy
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from pbqp_decoder import CALIBRATION, inputs
from pbqp_filter_runtime import Conv, configure, time_decoders
from pbqp_packet import DOMAINS, SIZE, RoundedConv, load_packet, write_packet
from pbqp_quartet import fit, search
from pbqp_quartet_codec import alphabet, decode
from pbqp_quartet_quality import evaluate


def calibrate(net, z, block, domain, sweeps, fit_layer=fit):
    original = net.decoder
    candidate = copy.deepcopy(original)
    dense, current = z, z
    records, filters = [], []

    def internal(copy_layer, pos, correction=None):
        bank, report, data = fit_layer(Path("solve").resolve(), copy_layer, dense, current,
                                       correction, pos, domain, sweeps, search)
        records.append(report)
        filters.append(data)
        copy_layer.weight.copy_(bank)
        return RoundedConv(copy_layer, pos != 0)

    for i, stage in enumerate(original):
        if isinstance(stage, block):
            a, b = dense, current
            delta = b.double()-a.double()
            for pos, part in enumerate(stage.conv):
                branch = candidate[i].conv
                if isinstance(part, torch.nn.Conv2d):
                    branch[pos] = internal(branch[pos], pos, delta)
                dense = part(dense)
                current = branch[pos](current)
            dense = stage.fuse(dense+a)
            current = candidate[i].fuse(current+b)
        else:
            if isinstance(stage, torch.nn.Conv2d):
                if stage.in_channels == stage.out_channels == 64:
                    assert stage.bias is None and current.min() >= 0
                    candidate[i] = internal(candidate[i], 2)
                else:
                    w = candidate[i].weight
                    w.copy_(w.half().float())
            dense = stage(dense)
            current = candidate[i](current)
    assert len(filters) == 33 and torch.equal(current, candidate(z))
    return filters, records, current


def native_reader(lib):
    tables = {}

    def create(data, domain, layer, unsigned):
        if domain not in tables:
            rows = alphabet(domain)[0]
            table = torch.zeros((4096, 4), dtype=torch.int8)
            table[:len(rows)] = torch.from_numpy(rows.astype(np.int8))
            tables[domain] = table
        decode(data, domain)  # Reject indices outside the logical alphabet.
        src = torch.from_numpy(np.frombuffer(data, np.uint8).copy())
        return Conv(src, tables[domain], lib, RoundedConv(layer, unsigned), False)

    return create


def check_corruption(packet, architecture):
    path = packet.with_suffix(".invalid")
    original = packet.read_bytes()
    for payload in (original[:-1], original[:-1]+bytes([original[-1] ^ 1])):
        path.write_bytes(payload)
        try:
            load_packet(path, architecture)
        except ValueError:
            continue
        raise AssertionError("corrupt file accepted")
    path.unlink()


@torch.inference_mode()
def prepare(models, root, dest, name, architecture):
    known = json.loads((root/"2026-12-27-pbqp-sat/capture/manifest.json").read_text())
    for path in models.iterdir():
        if path.is_file():
            assert hashlib.sha256(path.read_bytes()).hexdigest() == known[path.name]
    net = architecture.TAESD(str(models/f"{name}_encoder.pth"), str(models/f"{name}_decoder.pth")).eval()
    z = net.encoder(inputs(models, CALIBRATION))
    size = sum(t.numel()*t.element_size() for t in net.decoder.state_dict().values())
    assert size == 4917772
    for domain in DOMAINS:
        for sweeps in ((0, 6) if domain == "hybrid" else (6,)):
            start = time.perf_counter()
            filters, records, output = calibrate(net, z, architecture.Block, domain, sweeps)
            key = f"{domain}_{sweeps}"
            path = dest/(key+".bin")
            write_packet(path, name, domain, net.decoder, architecture.Block, filters)
            assert path.stat().st_size == SIZE == 524108
            loaded = load_packet(path, architecture, name)
            assert torch.equal(loaded(z), output)
            check_corruption(path, architecture)
            info = dict(key=key, size=SIZE, fp32=size, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                        fit_and_check_s=time.perf_counter()-start, layers=records)
            print(key, info["fit_and_check_s"], flush=True)
            (dest/(key+".json")).write_text(json.dumps(info)+"\n")


@torch.inference_mode()
def replay(models, root, images, dest, name, architecture):
    lib = configure("packet")
    factory = native_reader(lib)
    paths = sorted(dest.glob("*.bin"))
    assert [p.stem for p in paths] == ["dense_6", "hybrid_0", "hybrid_6", "sparse_6"]
    # Construct and run all four models before loading the reference checkpoint.
    plans = {}
    test = torch.linspace(-1, 1, 16**3).reshape(1, 16, 16, 16)
    for path in paths:
        plan = load_packet(path, architecture, name, factory)
        assert torch.isfinite(plan(test)).all()
        assert sum(isinstance(layer, Conv) for layer in plan.modules()) == 33
        plans[path.stem] = plan

    net = architecture.TAESD(str(models/f"{name}_encoder.pth"), str(models/f"{name}_decoder.pth")).eval()
    z = net.encoder(inputs(models, CALIBRATION))
    for plan in (net.decoder, *plans.values()):
        plan.to(memory_format=torch.channels_last)
    timer = {"fp32": net.decoder, "packed": plans["hybrid_6"],
             "dense": plans["dense_6"], "sparse": plans["sparse_6"]}
    times = time_decoders(timer, [x.contiguous(memory_format=torch.channels_last) for x in z.split(1)])
    (dest/"timing.json").write_text(json.dumps(times)+"\n")
    files = sorted(images.glob("*.jpg"))
    ids = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    assert ids == json.loads((root/"2026-12-27-pbqp-prune/test/test.json").read_text())
    evaluate(net, plans, images, dest, files)


if __name__ == "__main__":
    stage, models, root, images, dest, name = sys.argv[1:]
    sys.path.insert(0, str(Path(models).resolve()))
    import taesd

    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4 if stage == "fit" else 1)
    Path(dest).mkdir(exist_ok=True)
    if stage == "fit":
        prepare(Path(models), Path(root), Path(dest), name, taesd)
    elif stage == "replay":
        replay(Path(models), Path(root), Path(images), Path(dest), name, taesd)
    else:
        raise ValueError(stage)
