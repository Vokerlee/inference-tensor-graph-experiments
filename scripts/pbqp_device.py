"""Run a host parity check, or explicitly opt into measuring a CUDA device."""

import argparse
import json
import subprocess
from pathlib import Path
from statistics import median

import numpy as np

from pbqp_frontier import site_model

FIELDS = ["total", "prepare", "send", "execute", "receive", "merge", "upload_B", "download_B"]


def profile(program, record, device):
    q = site_model(record)
    inputs = " ".join(map(str, q[np.triu_indices(30)].tolist()))
    options = ["--cuda"] if device else []
    run = subprocess.run([program, *options], input=inputs, capture_output=True, text=True)
    if run.returncode:
        raise RuntimeError(run.stderr)
    raw, order = {}, {}
    for line in run.stdout.splitlines():
        rnd, name, *values = line.split()
        paths = raw.setdefault(name, [])
        assert int(rnd) == len(paths) and len(values) == len(FIELDS)
        paths.append(list(map(int, values)))
        order.setdefault(rnd, []).append(name)
    assert len(raw) == 6 and all(len(x) == (31 if device else 9) for x in raw.values())
    summary = {}
    for name, rows in raw.items():
        fields = dict(zip(FIELDS, map(median, zip(*rows)), strict=True))
        if not name.startswith("cpu"):
            assert (fields["send"] > 0) == device and (fields["receive"] > 0) == device
            ref = np.asarray(raw["cpu4"])[:, 0]
            samples = np.asarray(rows)
            budget = ref - samples[:, 1] - samples[:, 5]
            fields["remaining_ns"] = float(np.median(budget))
            if device:
                ratio = ref / samples[:, 0]
                resampled = np.random.default_rng(814).choice(ratio, size=(5000, len(ratio)))
                fields["cpu4_over_total"] = [float(np.median(ratio)), *np.quantile(
                    np.median(resampled, axis=1), [.025, .975])]
        summary[name] = fields
    return dict(medians=summary, setup=run.stderr, raw=raw, order=order)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program")
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True)
    mode = "cuda" if args.cuda else "host-parity"
    results = dict(mode=mode, fields=FIELDS, host=subprocess.check_output(["lscpu"], text=True))
    for name in ("taesd", "taesdxl"):
        record = json.loads((args.source / f"{name}.json").read_text())
        results[name] = profile(args.program, record, args.cuda)
    (args.out / f"{mode}.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
