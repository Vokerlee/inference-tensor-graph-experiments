"""Cross solver and parallel schedule under the same decoder preparation path."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
import hashlib
import json
from pathlib import Path
import random
from statistics import median
import sys
import time

import torch

from pbqp_decoder import CALIBRATION, inputs
from pbqp_direct import SelectCodes
from pbqp_folded import run
from pbqp_order_writer import Planner
from pbqp_packet import load_packet, write_packet
from pbqp_packet_eval import calibrate
from pbqp_parallel_fits import route
from pbqp_preview import architecture
from pbqp_squares import embed


# Proposal scheduling, graph algorithm, graph workers. The common tensor
# operations use four threads even in the serial decision control.
METHODS = {
    "split": ("orders", "split", 4),
    "reduced": ("orders", "reduced", 4),
    "direct": ("orders", "original", 4),
    "folded": ("orders", "folded", 4),
    "serial": ("serial", "folded", 1),
    "rows": ("rows", "folded", 4),
}


class Audit:
    def __init__(self, mode, workers):
        self.mode = mode
        self.workers = workers
        self.control = Planner(mode) if mode in {"split", "reduced"} else None
        self.costs = hashlib.sha256()
        self.assignment = hashlib.sha256()
        self.prefixes = []
        self.build = self.solve = 0

    def __call__(self, codes, steps, gram, cross, tables, probe):
        self.costs.update(tables)
        before = time.perf_counter_ns()
        if self.control:
            prepared = before
            result = self.control(codes, steps, gram, cross, tables, probe)
        else:
            guide = embed(codes, steps, gram, cross, tables)
            prepared = time.perf_counter_ns()
            result = run(tables, guide, self.workers, int(self.mode == "folded"))
        self.solve += time.perf_counter_ns()-prepared
        self.build += prepared-before
        self.assignment.update(result[:, :30].tobytes())
        if self.control is None:
            self.prefixes.extend(result[:, 30].tolist())
        return result


def fit_one(key, net, arch, z, dest, name, shared, pool, verify):
    schedule, mode, workers = METHODS[key]
    audit = Audit(mode, workers)
    method = route(schedule, shared, pool)
    selector = partial(method, "exact", probes=[], planner=audit, audit=verify)
    path = dest/"check.bin"
    before = time.perf_counter_ns()
    data, rows, expected = calibrate(net, z, arch.Block, "ball", 1, selector)
    write_packet(path, name, "ball", net.decoder, arch.Block, data)
    total = time.perf_counter_ns()-before
    assert path.stat().st_size == 524108 and len(rows) == 33
    assert torch.equal(load_packet(path, arch, name)(z), expected)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    path.unlink()
    return dict(total=total, setup=audit.build, solve=audit.solve,
                allocation=audit.build+audit.solve,
                proposals=sum(row["proposals_ns"] for row in rows),
                tables=sum(row["tables_ns"] for row in rows),
                hash=digest, costs=audit.costs.hexdigest(),
                assignments=audit.assignment.hexdigest(),
                nodes=sum(audit.prefixes), peak=max(audit.prefixes, default=0))


@torch.inference_mode()
def main(models, dest, name):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    dest.mkdir(exist_ok=True)
    arch = architecture(models, name)
    net = arch.TAESD(str(models/f"{name}_encoder.pth"), str(models/f"{name}_decoder.pth")).eval()
    z = net.encoder(inputs(models, CALIBRATION))
    shared = {n:SelectCodes("libquartet.so", method="ball", threads=n) for n in (1, 4)}
    rng = random.Random(16031)
    trials, checked, counts = [], set(), set()
    with ThreadPoolExecutor(max_workers=4, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        for i in range(6):
            order = list(METHODS)
            rng.shuffle(order)
            trial = {}
            for key in order:
                row = fit_one(key, net, arch, z, dest, name, shared, pool, i == 0)
                checked.add((row["hash"], row["costs"], row["assignments"]))
                assert len(checked) == 1, (name, i, key, checked)
                if row["nodes"]:
                    counts.add((row["nodes"], row["peak"]))
                    assert len(counts) == 1
                trial[key] = row
                print(name, i, key, row["total"]*1e-9, flush=True)
            trials.append(trial)
            (dest/"comparison.json").write_text(json.dumps(trials, indent=2)+"\n")
    for key in METHODS:
        for field in ("solve", "allocation", "total"):
            values = [trial[key][field] for trial in trials[1:]]
            ratios = [trial[key][field]/trial["folded"][field] for trial in trials[1:]]
            print(name, key, field, median(values)*1e-9, median(ratios), min(ratios), max(ratios))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:3]), sys.argv[3])
