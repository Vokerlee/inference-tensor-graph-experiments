"""Separate activation capture from the OpenMP executable's launch affinity."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def capture(models, root, output):
    import torch

    from pbqp_capture import NAMES
    from pbqp_decoder import CALIBRATION, inputs
    from pbqp_signed import encode, profile

    known = json.loads((root / "2026-12-27-pbqp-sat/capture/manifest.json").read_text())
    for path in models.iterdir():
        if path.is_file():
            assert hashlib.sha256(path.read_bytes()).hexdigest() == known[path.name]
    sys.path.insert(0, str(models.resolve()))
    from taesd import TAESD

    with torch.inference_mode():
        torch.set_num_threads(2)
        torch.use_deterministic_algorithms(True)
        batch = inputs(models, CALIBRATION)
        cases, stream = 0, bytearray()
        for name in NAMES:
            net = TAESD(str(models/f"{name}_encoder.pth"), str(models/f"{name}_decoder.pth")).eval()
            body, record = profile(net, batch)
            cases += len(record["rows"])
            stream.extend(body)
        assert cases == 25
        output.write_bytes(encode([cases])+stream)
        print(json.dumps(sorted(os.sched_getaffinity(0))))


def replay(program, path, cpus, screen=False):
    import numpy as np

    command = ["taskset", "--cpu-list", ",".join(map(str, cpus)), program]
    methods = ["single", "restart", "expanded", "pair"]
    if screen:
        command.append("--screen")
        methods.extend(["forward", "wide_filter", "signed_filter"])
    with path.open("rb") as stream:
        run = subprocess.run(command, stdin=stream, text=True, capture_output=True,
                             timeout=160, check=True)
    label, places, *bindings = run.stderr.split()
    assert label == "places" and len(bindings) == 4
    bindings = list(map(int, bindings))
    assert set(bindings).issubset(cpus)
    assert len(set(bindings)) == min(4, len(cpus))
    times, order, plans = {}, [], []
    for line in run.stdout.splitlines():
        if line.startswith("plan "):
            plans.append(line)
            continue
        op, method, team, elapsed = line.split()
        assert op == "run"
        key = methods[int(method)]+team
        times.setdefault(key, []).append(int(elapsed))
        order.append(key)
    assert len(plans) == 75 and len(times) == 2*len(methods) and all(len(t) == 15 for t in times.values())
    ratios = {}
    pairs = [("expanded1", "pair1"), ("expanded4", "pair4"),
             ("pair1", "pair4"), ("restart4", "pair4"), ("restart1", "restart4")]
    if screen:
        pairs.extend([("expanded4", "forward4"), ("pair4", "forward4"),
                      ("wide_filter4", "signed_filter4"), ("forward4", "signed_filter4"),
                      ("forward1", "forward4"), ("signed_filter1", "signed_filter4"),
                      ("expanded4", "wide_filter4"), ("expanded4", "signed_filter4")])
    for a, b in pairs:
        values = np.array(times[a])/times[b]
        ix = np.random.default_rng(108).integers(0, len(values), size=(5000, len(values)))
        ratios[a+"_over_"+b] = [float(np.median(values)),
                                *np.quantile(np.median(values[ix], axis=1), [.025, .975])]
    return dict(order=order, samples=times, places=int(places), threads=bindings,
                ratios=ratios, medians_ms={key: float(np.median(v)/1e6) for key, v in times.items()},
                plan_sha256=hashlib.sha256("\n".join(plans).encode()).hexdigest())


def main(program, models, root, dest):
    # This process has not loaded any library that initializes OpenMP.
    cpus = sorted(os.sched_getaffinity(0))
    assert len(cpus) >= 4
    path = Path("graphs.bin")
    cmd = [sys.executable, "-B", __file__, "capture", models, root, path]
    inherited = json.loads(subprocess.check_output(cmd, text=True))
    assert set(inherited).issubset(cpus)
    result = dict(available=cpus, after_capture=inherited,
                  graph_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    for key, mask in [("inherited", inherited), ("restored", cpus)]:
        row = replay(program.resolve(), path, mask)
        print(key, row["threads"], row["medians_ms"], flush=True)
        result[key] = row
    assert result["inherited"]["plan_sha256"] == result["restored"]["plan_sha256"]
    screened = replay(program.resolve(), path, cpus, screen=True)
    assert screened["plan_sha256"] == result["restored"]["plan_sha256"]
    result["comparison"] = screened
    print("screen", screened["medians_ms"], flush=True)
    dest.mkdir(exist_ok=True)
    (dest / "placement.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    if sys.argv[1] == "capture":
        capture(*map(Path, sys.argv[2:]))
    else:
        main(*map(Path, sys.argv[1:]))
