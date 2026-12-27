"""What does an exact bound buy over pairwise improvement on the same host?"""

import ctypes
from functools import partial
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
import torch

from pbqp_decoder import CALIBRATION, inputs
from pbqp_expand import prepared
from pbqp_filter_runtime import configure
from pbqp_flux_columns import pair, third_shard
from pbqp_generated import compare
from pbqp_order_writer import Planner, write
from pbqp_packet_eval import calibrate
from pbqp_preview import architecture
from pbqp_recombine import evaluate, fit

MODES = ("descent", "pairs", "guided4")


def neighbors():
    """All replacements of up to two positions for an independent gather."""
    for i, j in combinations(range(9), 2):
        for a in range(9):
            for b in range(9):
                yield i, j, a, b


def check_pair_trajectory(net, arch, z):
    swaps = np.asarray(list(neighbors()))
    row = np.arange(len(swaps))
    layers = []

    def inspect(codes, steps, gram, cross, tables, probe):
        params = codes, steps, gram, cross, tables, probe
        pairs = Planner("pairs")(*params)
        opt = Planner("guided4")(*params)
        np.testing.assert_array_equal(pairs[:, :20], opt[:, :20])
        values = pairs[:, 20]
        assert (opt[:, 20] <= values).all() and (values <= pairs[:, 10]).all()
        choices = np.repeat(pairs[probe:probe+1, 21:30], len(swaps), axis=0)
        choices[row, swaps[:, 0]] = swaps[:, 2]
        choices[row, swaps[:, 1]] = swaps[:, 3]
        assert evaluate(tables[probe:probe+1], choices).min() == values[probe]
        layers.append(dict(probe=probe, pair_gains=(pairs[:, 10]-values).tolist(),
                           exact_gains=(values-opt[:, 20]).tolist()))
        return pairs

    method = partial(fit, "exact", probes=[], planner=inspect)
    calibrate(net, z, arch.Block, "ball", 1, method)
    assert len(layers) == 33
    return layers


@torch.inference_mode()
def main(models, prior, dest):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    dest.mkdir(exist_ok=True)
    name = "taef1"
    arch = architecture(models, name)
    net = arch.TAESD(str(models/f"{name}_encoder.pth"), str(models/f"{name}_decoder.pth")).eval()
    z = net.encoder(inputs(models, CALIBRATION))
    audit = check_pair_trajectory(net, arch, z)
    records, hashes = [], {}
    random = np.random.default_rng(1285)
    for i in range(4):
        record = {}
        for mode in random.permutation(MODES):
            item = write(mode, net, arch, z, dest, name, verify=(i == 0))
            identity = (item["hash"], item["assignments"])
            assert hashes.setdefault(mode, identity) == identity
            record[mode] = item
            print(i, mode, item["total"]*1e-9, item["hash"], flush=True)
        if i:
            records.append(record)
    lib = configure("packet")
    lib.quantize_input.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                                   ctypes.c_int, ctypes.c_int]
    lib.quantize_input.restype = ctypes.c_float
    table, _ = third_shard()
    sample, _, _ = pair(table, 0)
    plans = {"fp32":net.decoder.to(memory_format=torch.channels_last)}
    for mode in MODES:
        path = dest/(mode+".bin")
        plans[mode], _ = prepared(path, arch, name, sample, lib, 63, True)
        plans[mode].to(memory_format=torch.channels_last)
    for plan in plans.values():
        for _ in range(3):
            plan(sample)
    samples, errors = compare(table, lambda z:z, plans, complete=True)
    assert samples == json.loads(prior.read_text())["samples"]
    for key, result in (("costs", audit), ("fits", records), ("test", errors)):
        (dest/(key+".json")).write_text(json.dumps(result, allow_nan=False)+"\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:4]))
