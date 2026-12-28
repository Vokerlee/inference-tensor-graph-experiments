"""Evaluate the frozen ordering rule on all rows, with matched export costs."""

from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import json
from pathlib import Path
import random
from statistics import median
import time

import torch

from pbqp_decoder import CALIBRATION, HELD_OUT, inputs
from pbqp_direct import SelectCodes
from pbqp_order_writer import Planner, write
from pbqp_parallel_fits import route
from pbqp_preview import architecture
from pbqp_volume import build, run


# "serial" varies only search threads. All schedules use the same
# parallel proposal loop. "split" is an independent table-only control.
METHODS = {"volume": 4, "fixed": 4, "serial": 1, "spread": 4, "split": 4, "reduced": 4}
DEVELOPMENT = ("volume", "fixed", "serial", "spread", "split")
CONFIRMATION = ("volume", "fixed", "spread", "reduced")


class Ordered:
    def __init__(self, mode):
        self.order = "volume" if mode == "serial" else mode
        self.workers = METHODS[mode]
        self.assignment = hashlib.sha256()
        self.costs = hashlib.sha256()
        self.timers = []
        self.remaining = []
        self.pilot = []
        self.control = Planner(mode) if mode in {"split", "reduced"} else None

    def __call__(self, codes, steps, gram, cross, tables, probe):
        self.costs.update(tables)
        before = time.perf_counter_ns()
        if self.control is None:
            guide, order = build(codes, steps, gram, cross, tables, self.order)
            ready = time.perf_counter_ns()
            result = run(tables, guide, order, self.workers)
        else:
            ready = before
            result = self.control(codes, steps, gram, cross, tables, probe)
        self.timers.append((ready-before, time.perf_counter_ns()-ready))
        self.assignment.update(result[:, :30].tobytes())
        if self.control is None:
            counts = result[:, 30].tolist()
            self.pilot.append(counts.pop(probe))
            self.remaining.extend(counts)
        return result


@torch.inference_mode()
def main(models, dest, name, confirm=False, paired=False):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    dest.mkdir(exist_ok=True)
    arch = architecture(models, name)
    net = arch.TAESD(str(models/f"{name}_encoder.pth"), str(models/f"{name}_decoder.pth")).eval()
    names = " ".join(HELD_OUT.split()[:8]) if confirm else CALIBRATION
    methods = CONFIRMATION if confirm else DEVELOPMENT
    rounds = 12 if confirm else 5
    if paired:
        if not confirm:
            raise ValueError("A paired replay uses the confirmation images.")
        methods = ("volume", "reduced")
        rounds = 4
    manifest = {f: hashlib.sha256((models/f).read_bytes()).hexdigest() for f in names.split()}
    assert len(set(manifest.values())) == 8
    if confirm:
        original = {hashlib.sha256((models/f).read_bytes()).hexdigest() for f in CALIBRATION.split()}
        assert original.isdisjoint(manifest.values())
    (dest/"images.json").write_text(json.dumps(manifest, indent=2)+"\n")
    z = net.encoder(inputs(models, names))
    direct = {n:SelectCodes("libquartet.so", method="ball", threads=n) for n in (1, 4)}
    rng = random.Random(28419 if confirm else 4218)
    # Each measured method is first twice. Reverse the sequence for the
    # other decoder. The warm-up (index zero) is excluded from summaries.
    trials, checked, census = [], set(), {}
    with ThreadPoolExecutor(max_workers=4, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        method = route("orders", direct, pool)
        for i in range(rounds+1):
            order = list(methods)
            if paired:
                if (i in (2, 3)) != (name == "taef1"):
                    order.reverse()
            else:
                rng.shuffle(order)
            trial = {}
            for key in order:
                plan = Ordered(key)
                row = write(key, net, arch, z, dest, name, verify=i == 0,
                            fit_method=method, plan=plan)
                row["costs"] = plan.costs.hexdigest()
                checked.add((row["hash"], row["assignments"], row["costs"]))
                assert len(checked) == 1, (key, checked)
                if plan.control is None:
                    assert len(plan.remaining) == 2079 and len(plan.pilot) == 33
                    data = dict(remaining=plan.remaining, pilot=plan.pilot)
                    assert census.setdefault(plan.order, data) == data
                    row.update(nonpilot=sum(plan.remaining), peak=max(plan.remaining))
                trial[key] = row
                print(name, i, key, row["total"]*1e-9, flush=True)
            trials.append(trial)
            (dest/"counts.json").write_text(json.dumps(census)+"\n")
            (dest/"volume.json").write_text(json.dumps(trials, indent=2)+"\n")
    for key in methods:
        for field in ("solve", "allocation", "total"):
            values = [trial[key][field] for trial in trials[1:]]
            ratios = [trial[key][field]/trial["volume"][field] for trial in trials[1:]]
            print(name, key, field, median(values)*1e-9, median(ratios), min(ratios), max(ratios))
    for key, counts in census.items():
        print(key, sum(counts["remaining"]), max(counts["remaining"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("models", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("name", choices=("taesd3", "taef1"))
    parser.add_argument("--confirm", action="store_true")
    parser.add_argument("--paired", action="store_true",
                        help="four balanced pairs of volume and reduced on the same host")
    main(**vars(parser.parse_args()))
