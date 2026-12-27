"""Match integer assignments before comparing three triangular searches."""

import hashlib
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

from pbqp_decoder import CALIBRATION, inputs
from pbqp_feedback import fit_layer
from pbqp_packet import write_packet
from pbqp_packet_eval import calibrate
from pbqp_quartet import search


CASES = {"explicit4": ("block-enumerate", 4), "conditional4": ("block-hybrid", 4),
         "tree1": ("block-tree", 1), "tree4": ("block-tree", 4)}
ROUNDS = 11


class Benchmark:
    def __init__(self):
        self.data = []
        self.visits = []
        self.rng = random.Random(20271227)

    def __call__(self, program, domain, steps, initial, upper, rhs, passes):
        assert domain == "block-hybrid" and passes == 1
        ref, counts = search(program, "block-count", steps, initial, upper, rhs, 1)
        assert counts["prefixes"] >= counts["leaves"] >= 64*144
        self.visits.append(counts)
        rounds = []
        for rep in range(-1, ROUNDS):
            order = list(CASES)
            self.rng.shuffle(order)
            trial = {}
            for key in order:
                mode, threads = CASES[key]
                start = time.perf_counter_ns()
                code, row = search(program, mode, steps, initial, upper, rhs, 1, threads)
                row["process_ns"] = time.perf_counter_ns()-start
                if not torch.equal(ref, code):
                    raise AssertionError((len(self.data), key, int((ref != code).sum())))
                for field in ("updates", "input_sha256"):
                    assert counts[field] == row[field]
                trial[key] = row
            if rep >= 0:
                rounds.append(trial)
        self.data.append(rounds)
        print("layer", len(self.data), "matched", counts["prefixes"], flush=True)
        return ref, counts.copy()


def summarize(data, key):
    totals = {case: np.array([sum(layer[r][case][key] for layer in data)/1e6
                              for r in range(ROUNDS)]) for case in CASES}
    metrics = {k: dict(ms=v.tolist(), median=float(np.median(v))) for k, v in totals.items()}
    draw = np.random.default_rng(1081).integers(0, ROUNDS, size=(5000, ROUNDS))
    for k in ("explicit4", "conditional4", "tree1"):
        ratios = totals[k]/totals["tree4"]
        boot = np.median(ratios[draw], axis=1)
        metrics[k].update(ratio=float(np.median(ratios)),
                          interval=np.quantile(boot, [.025, .975]).tolist())
    return metrics


@torch.inference_mode()
def main(models, root, dest, name):
    known = json.loads((root/"2026-12-27-pbqp-sat/capture/manifest.json").read_text())
    for path in models.iterdir():
        if path.is_file():
            assert hashlib.sha256(path.read_bytes()).hexdigest() == known[path.name]
    sys.path.insert(0, str(models.resolve()))
    import taesd

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    dest.mkdir(exist_ok=True)
    net = taesd.TAESD(str(models/f"{name}_encoder.pth"), str(models/f"{name}_decoder.pth")).eval()
    z = net.encoder(inputs(models, CALIBRATION))
    benchmark = Benchmark()

    def measured(program, layer, dense, current, skip, pos, domain, sweeps, solver):
        return fit_layer("block", program, layer, dense, current, skip, pos, domain,
                         sweeps, benchmark)

    data, rows, _ = calibrate(net, z, taesd.Block, "hybrid", 1, measured)
    path = dest/"tree.bin"
    write_packet(path, name, "hybrid", net.decoder, taesd.Block, data)
    assert len(benchmark.data) == len(rows) == 33
    summary = {k: summarize(benchmark.data, k) for k in ("search_ns", "process_ns")}
    summary["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    summary["factors_ms"] = sum(row["factor_ns"] for row in rows)/1e6
    summary["decisions"] = len(rows)*64*144
    for field in ("prefixes", "leaves"):
        summary[field] = sum(row[field] for row in benchmark.visits)
    for key, result in (("summary", summary), ("trials", benchmark.data),
                        ("visits", benchmark.visits)):
        (dest/(key+".json")).write_text(json.dumps(result)+"\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:4]), sys.argv[4])
