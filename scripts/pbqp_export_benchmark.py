"""Time complete, checked file preparation and replay a decoder from disk."""

import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np
from PIL import Image, ImageOps
import torch

from pbqp_decoder import CALIBRATION, inputs
from pbqp_direct import SelectCodes
from pbqp_packet import load_packet
from pbqp_preview import architecture, export


ROUNDS = 5


def summaries(times, key):
    raw = {name:np.asarray([trial[name][key] for trial in times])/1e6 for name in times[0]}
    estimates = {}
    for name, values in raw.items():
        ratios = values/raw["tree"]
        estimates[name] = dict(ms=values.tolist(), median_ms=float(np.median(values)),
                               median_ratio=float(np.median(ratios)), wins=int((ratios > 1).sum()))
    return estimates


def verify(net, inputs_dir, module, name, path):
    with Image.open(inputs_dir/"building.jpg") as image:
        x = ImageOps.fit(image.convert("RGB"), (512, 512), Image.Resampling.BICUBIC)
        batch = torch.from_numpy(np.array(x)).permute(2, 0, 1).float()[None]/255
    z = net.encoder(batch)
    sample = path.with_suffix(".npy")
    np.save(sample, z.numpy(), allow_pickle=False)
    reference = load_packet(path, module, name)(z).clamp(0, 1)
    expected = reference[0].permute(1, 2, 0).mul(255).round().byte().numpy()
    empty = path.parent/"without_checkpoints"
    empty.mkdir()
    (empty/"taesd.py").write_bytes((inputs_dir/"taesd.py").read_bytes())
    image = path.with_suffix(".png")
    tool = Path(__file__).with_name("pbqp_preview.py").resolve()
    child = subprocess.run([sys.executable, "-B", str(tool), "preview", "--model", name,
                            "--inputs", str(empty.resolve()), "--file", str(path.resolve()),
                            "--latent", str(sample.resolve()), "--image", str(image.resolve())],
                           cwd=empty, check=True, stdout=subprocess.PIPE, text=True, timeout=90)
    result = json.loads(child.stdout)
    assert result["rgb_sha256"] == hashlib.sha256(expected.tobytes()).hexdigest()
    with Image.open(image) as saved:
        assert np.array_equal(expected, np.array(saved))
    return result


@torch.inference_mode()
def main(inputs_dir, library, dest, name):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    dest.mkdir(exist_ok=True)
    module = architecture(inputs_dir, name)
    net = module.TAESD(str(inputs_dir/f"{name}_encoder.pth"),
                       str(inputs_dir/f"{name}_decoder.pth")).eval()
    z = net.encoder(inputs(inputs_dir, CALIBRATION))
    solvers = {key:SelectCodes(library, key) for key in ("enumerate", "conditional", "tree")}
    rng = random.Random(12791)
    path = dest/"fit.bin"
    baseline = None
    trials = []
    for rep in range(-1, ROUNDS):
        trial = {}
        order = list(solvers)
        rng.shuffle(order)
        for key in order:
            start = time.perf_counter_ns()
            expected, row = export(net, module.Block, z, name, path, solvers[key])
            assert torch.equal(expected, load_packet(path, module, name)(z))
            row["checked_ns"] = time.perf_counter_ns()-start
            if baseline is None:
                baseline = path.read_bytes()
            assert path.read_bytes() == baseline
            trial[key] = row
            print(name, rep, key, round(row["export_ns"]/1e9, 3), flush=True)
        if rep >= 0:
            trials.append(trial)
    result = dict(trials=trials, preview=verify(net, inputs_dir, module, name, path))
    for key in ("export_ns", "checked_ns", "selection_ns", "factors_ns"):
        result[key] = summaries(trials, key)
    (dest/"direct.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:4]), sys.argv[4])
