"""Evaluate three frozen decoder assignments at exactly six bits per activation."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from pbqp_capture import Capture, NAMES
from pbqp_decoder import inputs
from pbqp_groups import coefficients, score


def additive(weights, unary):
    """Minimum unary cost at the volume of the uniform A6 plan."""
    limit = sum(weights)
    dp = {0: (0, [])}
    for w, row in zip(weights, unary, strict=True):
        fresh = {}
        for used, (cost, prefix) in dp.items():
            for a, value in enumerate(row):
                new = used + w*a
                if new <= limit:
                    trial = (cost+int(value), prefix+[a])
                    if new not in fresh or trial < fresh[new]:
                        fresh[new] = trial
        dp = fresh
    return dp[limit][1]


def decisions(source, curve):
    weights, unary, pair = coefficients(source, 3)
    target = sum(weights)
    optimum = curve["3"]["plans"][str(target)]
    plans = {"uniform": [1]*len(weights), "independent": additive(weights, unary),
             "joint": optimum["choices"]}
    results = {}
    for key, choices in plans.items():
        bits = [8-2*a for a in choices]
        assert all(b in (4, 6, 8) for b in bits)
        assert sum(b*w for b, w in zip(bits, weights, strict=True)) == 6*target
        value = score(unary, pair, choices)
        assert value >= optimum["cost"]
        results[key] = dict(bits=bits, surrogate=value, errors=[], rgb_errors=[])
    assert results["joint"]["surrogate"] == optimum["cost"]
    return results


def contrast(left, right):
    a, b = np.asarray(left), np.asarray(right)
    assert a.shape == b.shape == (100,) and b.sum() > 0
    ix = np.random.default_rng(1287).integers(0, 100, size=(5000, 100))
    decrease = 1-a[ix].sum(axis=1)/b[ix].sum(axis=1)
    return dict(relative=float(1-a.sum()/b.sum()), interval=np.quantile(decrease, [.025, .975]).tolist(),
                wins=int(sum(a < b)), ties=int(sum(a == b)), losses=int(sum(a > b)),
                saved=float(np.maximum(b-a, 0).sum()), lost=float(np.maximum(a-b, 0).sum()))


@torch.inference_mode()
def main(models, root, images, dest):
    sys.path.insert(0, str(models.resolve()))
    from taesd import TAESD, Block

    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    dest.mkdir(exist_ok=True)
    capture = root / "2026-12-27-pbqp-sat/capture"
    curves = root / "2026-12-27-pbqp-groups/indexed"
    known = json.loads((capture / "manifest.json").read_text())
    for path in models.iterdir():
        if path.is_file():
            assert hashlib.sha256(path.read_bytes()).hexdigest() == known[path.name]
    experiments = {}
    for name in NAMES:
        source = json.loads((capture / f"{name}.json").read_text())
        ref = json.loads((curves / f"{name}.json").read_text())
        experiments[name] = dict(shapes=source["shapes"], results=decisions(source, ref),
                                 payload_bits=6*source["unit"]*sum(source["weights"]))
    # The validation set is accessed only after all plans have been fixed.
    files = sorted(images.glob("*.jpg"))
    assert len(files) == 100
    hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
    assert not set(hashes.values()).intersection(known.values())
    (dest / "manifest.json").write_text(json.dumps(hashes, indent=2)+"\n")
    for name, spec in experiments.items():
        net = TAESD(str(models / f"{name}_encoder.pth"), str(models / f"{name}_decoder.pth")).eval()
        results = spec["results"]
        for start in range(0, len(files), 4):
            names = " ".join(path.name for path in files[start:start+4])
            run = Capture(net, inputs(images, names), Block)
            assert run.shapes == spec["shapes"]
            for row in results.values():
                error = run.error(row["bits"]).view_as(run.fp)
                row["errors"].extend(error.square().mean(dim=(1, 2, 3)).tolist())
                row["rgb_errors"].extend(error[:, :3].square().mean(dim=(1, 2, 3)).tolist())
        for row in results.values():
            row["mse"] = float(np.mean(row["errors"]))
            row["rgb"] = float(np.mean(row["rgb_errors"]))
        for key in ("uniform", "independent"):
            for field in ("errors", "rgb_errors"):
                results[key][field+"_joint_gain"] = contrast(results["joint"][field], results[key][field])
        (dest / f"{name}.json").write_text(json.dumps(spec)+"\n")
        print(name, {k: v["mse"] for k, v in results.items()}, flush=True)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
