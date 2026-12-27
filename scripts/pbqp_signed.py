"""Calibrate signed 2:4 graphs and replay the selected masks on unseen inputs."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from pbqp_capture import NAMES
from pbqp_decoder import CALIBRATION, inputs
from pbqp_prune import DROP
from pbqp_prune_eval import evaluate, feature, masks, moment, outputs, readout

SCALE = 2**43
METHODS = ("single", "restart", "expanded", "pair")


def encode(array):
    return np.asarray(array, dtype="<i8").tobytes()


def row_model(h, weights, cross=None, energy=0.):
    w = weights.reshape(144, 4)
    center = .5*weights
    assert np.array_equal(DROP[:3]+DROP[::-1][:3], np.ones((3, 4)))
    dirs = w[:, None, :]*(DROP[:3]-.5)
    matrix = h.reshape(144, 4, 144, 4)
    left = np.einsum("iak,ikjl->iajl", dirs, matrix)
    edge = np.einsum("iajl,jbl->iajb", left, dirs)
    # For activation matrix X and current residual r, minimize
    # mean ||r - X e||². Only the linear field and the constant change.
    linear = h @ center
    constant = float(center @ linear)
    if cross is not None:
        linear = linear - cross
        constant += float(energy - 2*center @ cross)
    field = 2*np.einsum("iak,ik->ia", dirs, linear.reshape(144, 4))
    ids = np.arange(144)
    base = np.diagonal(edge[ids, :, ids, :], axis1=1, axis2=2)
    assert np.max(np.abs(edge-edge.transpose(2, 3, 0, 1))) < 1e-12
    i, j = np.triu_indices(144, 1)
    raw = np.concatenate((np.stack((base, field), axis=1).ravel(), 2*edge[i, :, j, :].ravel()))
    assert np.isfinite(raw).all() and np.abs(raw).max()*SCALE < 10**14
    unary = np.abs(w)*np.sqrt(h.diagonal()).reshape(144, 4)
    drops = DROP*w[:, None, :]
    isolated = np.einsum("iak,ikl,ial->ia", drops, matrix[ids, :, ids, :], drops)
    seeds = [np.argmin(np.abs(w) @ DROP.T, axis=1), np.argmin(unary @ DROP.T, axis=1),
             np.argmin(isolated, axis=1)]
    data = encode(seeds) + encode(np.rint(SCALE*raw))
    return data, constant, seeds


def profile(net, batch):
    x = feature(net, batch)
    layer = net.decoder[readout(net)]
    begin = time.perf_counter_ns()
    h = moment(x)
    captured = time.perf_counter_ns()
    weights = layer.weight.double().permute(0, 2, 3, 1).flatten(1).numpy()
    stream = bytearray()
    rows = []
    for w in weights:
        data, constant, seeds = row_model(h, w)
        stream.extend(data)
        rows.append(dict(constant=constant, plans={k: dict(labels=v.tolist()) for k, v in
                         zip(("magnitude", "wanda", "isolated"), seeds, strict=True)}))
    ready = time.perf_counter_ns()
    return stream, dict(rows=rows, gram_ns=captured-begin, pack_ns=ready-captured)


def benchmark(program, stream, rows):
    data = encode([len(rows)])+stream
    cpus = os.sched_getaffinity(0)
    if len(cpus) < 4:
        raise RuntimeError("Need four available CPUs. Disable OpenMP binding in the capture parent.")
    env = dict(os.environ, OMP_PROC_BIND="close", OMP_PLACES="threads")
    result = subprocess.run([program], input=data, capture_output=True, env=env, timeout=160)
    if result.returncode:
        raise RuntimeError(result.stderr.decode()[-1500:])
    label, places, *workers = result.stderr.decode().split()
    bindings = list(map(int, workers))
    assert label == "places" and int(places) >= 4
    assert len(set(bindings)) == 4 and set(bindings).issubset(cpus)
    times, counts, order = {}, {0: 0, 1: 0, 3: 0}, []
    for line in result.stdout.decode().splitlines():
        tag, *items = line.split()
        mode, *values = map(int, items)
        if tag == "run":
            team, ns = values
            key = METHODS[mode]+str(team)
            times.setdefault(key, []).append(ns)
            order.append(key)
        else:
            assert tag == "plan"
            value, sweeps, pairs, *labels = values
            assert len(labels) == 144 and 0 <= min(labels) <= max(labels) < 6
            record = rows[counts[mode]]
            record["plans"][METHODS[mode]] = dict(cost=value, sweeps=sweeps,
                                                   corrections=pairs, labels=labels)
            counts[mode] += 1
    assert all(n == len(rows) for n in counts.values())
    assert len(times) == 8 and all(len(t) == 15 for t in times.values())
    ratios = {}
    for a, b in [("expanded1", "pair1"), ("expanded4", "pair4"),
                 ("pair1", "pair4"), ("restart4", "pair4")]:
        values = np.array(times[a])/times[b]
        ix = np.random.default_rng(108).integers(0, len(values), size=(5000, len(values)))
        ratios[a+"_over_"+b] = [float(np.median(values)),
                                *np.quantile(np.median(values[ix], axis=1), [.025, .975])]
    return dict(bindings=bindings, order=order, samples=times, ratios=ratios, sha256=hashlib.sha256(data).hexdigest(),
                medians_ms={key: float(np.median(v)/1e6) for key, v in times.items()})


def calibration(net, batch, spec):
    layer = net.decoder[readout(net)]
    x = feature(net, batch)
    for key, raw, _ in outputs(x, layer, masks(layer, spec["rows"])):
        for row, actual in zip(spec["rows"], raw.mean(0).tolist(), strict=True):
            plan = row["plans"][key]
            plan["measured"] = actual
            if "cost" in plan:
                estimate = plan["cost"]/SCALE + row["constant"]
                terms = 2*144 + 144*143//2
                assert abs(estimate-actual) <= terms/(2*SCALE)+1e-11
    for row in spec["rows"]:
        plans = row["plans"]
        assert plans["pair"]["cost"] <= plans["single"]["cost"]
        assert plans["restart"]["cost"] <= plans["single"]["cost"]


def comparison(a, b):
    a, b = np.array(a), np.array(b)
    ix = np.random.default_rng(1023).integers(0, len(a), size=(5000, len(a)))
    relative = 1-a[ix].sum(axis=1)/b[ix].sum(axis=1)
    return dict(gain=float(1-a.sum()/b.sum()), ci=np.quantile(relative, [.025, .975]).tolist(),
                wins=int(sum(a < b)), ties=int(sum(a == b)), losses=int(sum(a > b)),
                saved=float(np.maximum(b-a, 0).sum()), lost=float(np.maximum(a-b, 0).sum()))


@torch.inference_mode()
def main(program, models, root, images, dest):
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
    selected, stream = {}, bytearray()
    for name in NAMES:
        body, selected[name] = profile(network(name), batch)
        stream.extend(body)
    rows = [row for spec in selected.values() for row in spec["rows"]]
    assert len(rows) == 25
    timing = benchmark(program.resolve(), stream, rows)
    print(timing["medians_ms"], timing["ratios"], flush=True)
    (dest / "timing.json").write_text(json.dumps(timing, indent=2)+"\n")
    for name, spec in selected.items():
        calibration(network(name), batch, spec)
    files = sorted(images.glob("*.jpg"))
    assert len(files) == 200
    ids = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    val = json.loads((root / "2026-12-27-pbqp-uniform/manifest.json").read_text())
    assert not set(ids.values()).intersection(set(val.values()) | set(known.values()))
    (dest / "test.json").write_text(json.dumps(ids, indent=2)+"\n")
    for name, spec in selected.items():
        evaluate(network(name), spec, images, files, comparison)
        print(name, {k: v["visible_mse"] for k, v in spec["results"].items()}, flush=True)
        (dest / f"{name}.json").write_text(json.dumps(spec)+"\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
