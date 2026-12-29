"""Audit independent repairs at the layer inputs actually produced by pair descent.

Only pair descent supplies inputs to the next layer. No repair is fed back.
The exact comparator and the relative cutoff use identical costs on every row.
"""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch

from pbqp_compact import Export, within
from pbqp_decoder import CALIBRATION, HELD_OUT, inputs
from pbqp_direct import SelectCodes
from pbqp_order_writer import write
from pbqp_parallel_fits import route
from pbqp_preview import architecture
from pbqp_recombine import ROWS
from pbqp_retain import audit, repair
from pbqp_tolerance import offset


class Frozen:
    def __init__(self, keep_example):
        self.pair = Export("pair", False)
        self.timers = self.pair.timers
        self.assignment = self.pair.assignment
        self.records = []
        self.keep_example = keep_example
        self.sample = None

    def __call__(self, codes, steps, gram, cross, tables, probe, *, base):
        args = codes, steps, gram, cross, tables, probe
        result = self.pair(*args, base=base)
        initial = np.ascontiguousarray(result[:, 21:30])
        graphs = (tables, within(codes, steps, gram).reshape(ROWS, 324), offset(base), initial)
        rows = repair(self.pair.solve, graphs, 4, 100)
        control = Export("compact4", False)(*args, base=base)
        exact = control[:, 20].tolist()
        items = []
        for i, row in enumerate(rows):
            d = row["reference_units"]
            u, c = d+int(result[i, 20]), d+exact[i]
            lo, hi = row["lower_units"], row["selected_units"]
            required = 100*(u-c) > max(0, c)
            assert u == row["incumbent_units"] and u >= c and lo <= c <= hi
            assert 100*(hi-lo) <= max(0, lo)
            assert row["replaced"] is required and not row["refined"]
            assert not required or hi < row["threshold_units"]
            items.append([u, c, lo, hi, int(np.sum(initial[i] != row["labels"]))])
        if self.keep_example and self.sample is None and any(x[4] for x in items):
            self.sample = len(self.records), graphs, rows
        self.records.append(dict(sha256=sha256(tables).hexdigest(), values=items))
        return result


@torch.inference_mode()
def main(models, dest, name, cohort):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    dest.mkdir()
    arch = architecture(models, name)
    net = arch.TAESD(str(models/f"{name}_encoder.pth"), str(models/f"{name}_decoder.pth")).eval()
    direct = {1: SelectCodes("libquartet.so", method="ball", threads=1)}
    photos = [CALIBRATION, " ".join(HELD_OUT.split()[:8])][cohort]
    plan = Frozen(name == "taef1" and cohort == 0)
    with ThreadPoolExecutor(max_workers=4, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        fit = partial(route("orders", direct, pool), include_base=True)
        z = net.encoder(inputs(models, photos))
        exported = write("pair", net, arch, z, dest, name, verify=True, fit_method=fit, plan=plan)
    data = dict(name=name, cohort=cohort, train=photos.split(), file=exported["hash"],
                assignments=exported["assignments"], layers=plan.records)
    assert len(plan.records) == 33 and all(len(layer["values"]) == ROWS for layer in plan.records)
    values = [row for item in plan.records for row in item["values"]]
    print("required", sum(x[4] > 0 for x in values), "exact", sum(x[0] != x[1] for x in values),
          "changed sites", sum(x[4] for x in values), flush=True)
    if plan.sample is not None:
        i, graphs, rows = plan.sample
        data["example"] = i
        print("first affected layer", i, audit(graphs, rows, 100), flush=True)
        np.savez_compressed(dest/"layer.npz", tables=graphs[0], blocks=graphs[1],
                            offsets=graphs[2], incumbent=graphs[3])
        (dest/"answer.json").write_text(json.dumps(rows, separators=(",", ":"))+"\n")
    (dest/"repair.json").write_text(json.dumps(data, separators=(",", ":"))+"\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]))
