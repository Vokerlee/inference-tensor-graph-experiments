"""Evaluate factorized PBQP with dense, sparse and mixed quartet alphabets."""

import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from pbqp_codecs import activation, kernels
from pbqp_decoder import CALIBRATION, inputs
from pbqp_joint import Compressed
from pbqp_mask_flow import evaluate, moments
from pbqp_quartet_quality import evaluate as evaluate_test
from pbqp_quartet_codec import decode, encode, initialize


def search(program, domain, steps, initial, gram, cross, passes, workers=4):
    chunks = [np.asarray(a, dtype="<f8").tobytes() for a in (gram, cross, steps)]
    body = b"".join(chunks)+np.asarray(initial, dtype="<i4").tobytes()
    env = dict(os.environ, OMP_PROC_BIND="close", OMP_PLACES="threads")
    command = [program, domain, str(passes), str(workers)]
    result = subprocess.run(command, input=body, capture_output=True, timeout=90, env=env)
    if result.returncode:
        raise RuntimeError(result.stderr.decode()[-1500:])
    ns, updates, *cores = map(int, result.stderr.decode().split())
    visited = {}
    if domain == "block-count":
        visited = dict(prefixes=cores[-2], leaves=cores[-1])
        cores = cores[:-2]
    assert len(cores) == workers and len(set(cores)) == workers and min(cores) >= 0
    code = torch.from_numpy(np.frombuffer(result.stdout, dtype="<i4").copy())
    row = dict(input_sha256=hashlib.sha256(body).hexdigest(), search_ns=ns, updates=updates, **visited)
    return code.view_as(initial), row


def fit(program, layer, dense, current, skip_delta, pos, domain, passes, solver,
        initializer=initialize, statistics=moments):
    started = time.perf_counter_ns()
    initial, steps = initializer(layer.weight, domain)
    code = initial
    row = {}
    if passes:
        x = activation(current, pos != 0)
        target = F.conv2d(dense.double(), layer.weight.double(), padding=1)
        if pos == 4:
            target -= skip_delta
        gram, cross, energy = statistics(x, target)
        gram = (gram+gram.T)*.5
        code, row = solver(program, domain, steps, initial, gram, cross, passes)

        def score(z):
            w = (z.double()*steps.double()).flatten(1).numpy()
            return np.sum((w@gram-2*cross)*w, axis=1)+energy

        before, after = score(initial), score(code)
        assert np.all(after <= before+1e-10)
        value = F.conv2d(x.double(), kernels(code.double()*steps.double()), padding=1)
        measured = (value-target).square().mean(dim=(0, 2, 3)).numpy()
        discrepancy = float(np.max(np.abs(measured-after)))
        if not discrepancy < 1e-9:
            worst = int(np.argmax(np.abs(measured-after)))
            raise ArithmeticError(dict(
                position=pos, shape=list(x.shape), row=worst,
                original=float(before[worst]), estimated=float(after[worst]),
                measured=float(measured[worst]), max_delta=discrepancy,
                activation_peak=float(x.abs().max()), target_peak=float(target.abs().max()),
                target_energy=float(energy[worst]), environment=row,
            ))
        row.update(before=float(before.mean()), after=float(after.mean()),
                   discrepancy=discrepancy)
    expected = kernels(code*steps.float())
    if domain == "wide":
        data = b""
        bank = expected
    else:
        data = encode(code, steps, domain)
        bank = decode(data, domain)
        assert torch.equal(bank, expected)
        row.update(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    row["changed"] = int((initial != code).any(dim=-1).sum())
    row["outside_dense"] = int((code.abs() > 3).any(dim=-1).sum())
    row["over_two"] = int(((code != 0).sum(dim=-1) > 2).sum())
    row["total_ns"] = time.perf_counter_ns()-started
    return bank, row, data


def make_plan(program, decoder, latent, block_type, domain, passes, dest, solver=search):
    dense, current = latent, latent
    rows = []
    stream = bytearray()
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
            bank, row, data = fit(program, part, dense, current, skip_delta, pos, domain, passes, solver)
            rows.append(row)
            stream.extend(data)
            new.conv[pos] = Compressed(new.conv[pos], bank, pos != 0)
            dense, current = part(dense), new.conv[pos](current)
        dense = layer.fuse(dense+skip0)
        current = new.fuse(current+skip1)
    assert len(rows) == 30
    if domain != "wide":
        assert len(stream) == 449280
        dest.write_bytes(stream)
    torch.testing.assert_close(network(latent), current, atol=0, rtol=0)
    return network, rows


@torch.inference_mode()
def main(program, models, root, images, dest, checkpoint='taesd3'):
    known = json.loads((root/"2026-12-27-pbqp-sat/capture/manifest.json").read_text())
    for path in models.iterdir():
        if path.is_file():
            assert hashlib.sha256(path.read_bytes()).hexdigest() == known[path.name]
    sys.path.insert(0, str(models.resolve()))
    from taesd import TAESD, Block

    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    dest.mkdir(exist_ok=True)
    assert checkpoint in ("taesd3", "taef1")
    net = TAESD(str(models/f"{checkpoint}_encoder.pth"), str(models/f"{checkpoint}_decoder.pth")).eval()
    latent = net.encoder(inputs(models, CALIBRATION))
    networks = {}
    for domain in ("dense", "sparse", "hybrid", "wide"):
        for passes in (0, 6):
            key = f"{domain}_{passes}"
            start = time.perf_counter()
            net_copy, rows = make_plan(program.resolve(), net.decoder, latent, Block,
                                       domain, passes, dest/(key+".bin"))
            networks[key] = net_copy
            print(key, time.perf_counter()-start, flush=True)
            (dest/(key+".json")).write_text(json.dumps(rows)+"\n")
    files = sorted(images.glob("*.jpg"))
    ids = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    validation = json.loads((root/"2026-12-27-pbqp-uniform/manifest.json").read_text())
    if images.name == "test":
        assert len(files) == 200 and not set(ids.values()) & set(validation.values())
        assert ids == json.loads((root/"2026-12-27-pbqp-prune/test/test.json").read_text())
        evaluate_test(net, networks, images, dest, files)
        return
    assert len(files) == 100 and ids == validation
    evaluate(net, networks, images, dest, files)
    dense_mse = []
    for i in range(0, len(files), 4):
        x = inputs(images, " ".join(path.name for path in files[i:i+4]))
        y = net.decoder(net.encoder(x)).clamp(0, 1)
        dense_mse.extend((y-x).double().square().mean(dim=(1, 2, 3)).tolist())
    (dest/"reference_mse.json").write_text(json.dumps(dense_mse)+"\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:6]), *sys.argv[6:])
