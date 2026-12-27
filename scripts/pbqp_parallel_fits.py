"""Parallelize the nine independent feedback proposals before exact search."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
import torch

from pbqp_decoder import CALIBRATION, inputs
from pbqp_direct import SelectCodes
from pbqp_order_writer import write
from pbqp_preview import architecture
from pbqp_recombine import fit


def route(mode, direct, pool):
    if mode == "process":
        return fit
    selector = direct[4 if mode == "rows" else 1]

    def select(policy, program, layer, dense, current, skip, pos, domain, sweeps, solver, **opts):
        return fit(policy, program, layer, dense, current, skip, pos, domain, sweeps,
                   selector, pool=pool if mode == "orders" else None, **opts)

    return select


@torch.inference_mode()
def main(models, dest, name):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    dest.mkdir(exist_ok=True)
    arch = architecture(models, name)
    net = arch.TAESD(str(models/f"{name}_encoder.pth"), str(models/f"{name}_decoder.pth")).eval()
    z = net.encoder(inputs(models, CALIBRATION))
    direct = {n:SelectCodes("libquartet.so", method="ball", threads=n) for n in (1, 4)}
    rng = np.random.default_rng(411)
    records, hashes = [], set()
    # PyTorch initializes a new worker from the process-wide setting.
    # Limit its own intra-op work explicitly before calling tensor operations.
    with ThreadPoolExecutor(max_workers=4, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        for i in range(6):
            trial = {}
            for mode in rng.permutation(["process", "serial", "rows", "orders"]):
                method = route(mode, direct, pool)
                assert torch.get_num_threads() == 4
                search = "guided1" if mode == "serial" else "guided4"
                row = write(search, net, arch, z, dest, name, verify=(i == 0), fit_method=method)
                hashes.add((row["hash"], row["assignments"]))
                assert len(hashes) == 1
                trial[mode] = row
                print(i, mode, row["total"]*1e-9, row["proposals"]*1e-9, flush=True)
            if i:
                records.append(trial)
    (dest/"parallel.json").write_text(json.dumps(records, allow_nan=False)+"\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:3]), sys.argv[3])
