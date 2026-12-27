"""Report CPU setup and exact dispatch sizes. No GPU time is estimated."""

import json
import subprocess
import sys
from pathlib import Path
from statistics import median

import numpy as np

from pbqp_frontier import site_model


def run(program, record):
    q = site_model(record)
    text = " ".join(map(str, q[np.triu_indices(30)].tolist()))
    data = subprocess.check_output([program], input=text, text=True, timeout=120)
    stats, orders = {}, {}
    for line in data.splitlines():
        rnd, label, ns, *metadata = line.split()
        if int(rnd) < 0:
            continue
        orders.setdefault(rnd, []).append(label)
        sizes = dict(zip(("boxes", "states", "blocks", "upload_B", "download_B"),
                         map(int, metadata), strict=True))
        out = stats.setdefault(label, dict(sizes=sizes, times_ns=[]))
        assert sizes == out["sizes"] and int(rnd) == len(out["times_ns"])
        out["times_ns"].append(int(ns))
    assert len(stats) == 5
    for key, entry in stats.items():
        t = entry["times_ns"]
        assert len(t) == 31
        entry["median_ns"] = median(t)
        if not key.startswith("cpu"):
            for workers in ("cpu1", "cpu4"):
                headroom = np.asarray(stats[workers]["times_ns"]) - np.asarray(t)
                samples = np.random.default_rng(814).choice(headroom, (5000, len(t)))
                entry[workers + "_headroom_ns"] = [
                    float(np.median(headroom)), *np.quantile(np.median(samples, axis=1), [.025, .975])]
    return dict(stats=stats, orders=orders)


def main(program, source, out):
    out.mkdir(exist_ok=True)
    records = {name: run(program, json.loads((source / f"{name}.json").read_text()))
               for name in ("taesd", "taesdxl")}
    records["host"] = subprocess.check_output(["lscpu"], text=True)
    records["compiler"] = subprocess.check_output(["g++", "--version"], text=True)
    (out / "dispatch.json").write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], *map(Path, sys.argv[2:]))
