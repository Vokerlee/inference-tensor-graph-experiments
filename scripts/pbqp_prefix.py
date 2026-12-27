"""Matched label-search benchmark on all 30 TAESD3 residual convolutions."""

import hashlib
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

from pbqp_decoder import CALIBRATION, inputs
from pbqp_quartet import make_plan, search


CASES = {"explicit4": ("enumerate", 4), "conditional1": ("hybrid", 1),
         "conditional4": ("hybrid", 4)}
ROUNDS = 11


class Benchmark:
    def __init__(self):
        self.data = []
        self.rng = random.Random(20271227)

    def __call__(self, program, domain, steps, initial, gram, cross, passes):
        assert domain == "hybrid" and passes == 6
        first = None
        rounds = []
        for rep in range(-1, ROUNDS):
            order = list(CASES)
            self.rng.shuffle(order)
            trial = {}
            for key in order:
                mode, threads = CASES[key]
                start = time.perf_counter_ns()
                code, row = search(program, mode, steps, initial, gram, cross, passes, threads)
                row["process_ns"] = time.perf_counter_ns()-start
                if first is None:
                    first = code, row
                ref, meta = first
                assert torch.equal(ref, code)
                for field in ("updates", "input_sha256"):
                    assert meta[field] == row[field]
                trial[key] = row
            if rep >= 0:
                rounds.append(trial)
        self.data.append(rounds)
        print("layer", len(self.data), "matched", first[1]["input_sha256"], flush=True)
        return first


def summarize(data, key):
    # Round r is the sum of measurements r over all 30 sites.
    totals = {case: np.array([sum(layer[r][case][key] for layer in data)/1e6
                              for r in range(ROUNDS)]) for case in CASES}
    metrics = {k: dict(ms=v.tolist(), median=float(np.median(v))) for k, v in totals.items()}
    draw = np.random.default_rng(1081).integers(0, ROUNDS, size=(5000, ROUNDS))
    for k in ("explicit4", "conditional1"):
        ratios = totals[k]/totals["conditional4"]
        boot = np.median(ratios[draw], axis=1)
        metrics[k].update(ratio=float(np.median(ratios)),
                          interval=np.quantile(boot, [.025, .975]).tolist())
    return metrics


@torch.inference_mode()
def main(program, models, root, dest):
    known = json.loads((root/"2026-12-27-pbqp-sat/capture/manifest.json").read_text())
    for path in models.iterdir():
        if path.is_file():
            assert hashlib.sha256(path.read_bytes()).hexdigest() == known[path.name]
    sys.path.insert(0, str(models.resolve()))
    from taesd import TAESD, Block

    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    dest.mkdir(exist_ok=True)
    net = TAESD(str(models/"taesd3_encoder.pth"), str(models/"taesd3_decoder.pth")).eval()
    latent = net.encoder(inputs(models, CALIBRATION))
    bench = Benchmark()
    _, rows = make_plan(program.resolve(), net.decoder, latent, Block, "hybrid", 6,
                        dest/"hybrid.bin", solver=bench)
    assert len(bench.data) == 30
    summary = {k: summarize(bench.data, k) for k in ("search_ns", "process_ns")}
    (dest/"trials.json").write_text(json.dumps(bench.data)+"\n")
    (dest/"summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    (dest/"plan.json").write_text(json.dumps([r["sha256"] for r in rows])+"\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
