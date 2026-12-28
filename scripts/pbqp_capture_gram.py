"""Capture one physical-order graph per decoder layer with compact Gram blocks."""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from pbqp_decoder import CALIBRATION, inputs
from pbqp_direct import SelectCodes
from pbqp_gram import decode, encode
from pbqp_order_writer import write
from pbqp_parallel_fits import route
from pbqp_preview import architecture
from pbqp_recombine import UNITS
from pbqp_squares import geometry
from pbqp_volume_trial import Ordered


class Capture(Ordered):
    def __init__(self):
        super().__init__("fixed")
        self.records = []

    def __call__(self, codes, steps, gram, cross, tables, probe):
        result = super().__call__(codes, steps, gram, cross, tables, probe)
        metric, _ = geometry(codes, steps, gram, cross)
        original = metric[probe:probe+1]*UNITS
        entries = tables[probe:probe+1].copy()
        blocks = encode(original)
        restored, _ = decode(entries, blocks, "blocks")
        discrepancy = np.abs(restored-original).max()
        if discrepancy > .251:
            raise ValueError(f"mismatched residual and PBQP table: {discrepancy}")
        self.records.append((entries, blocks, result[probe:probe+1].copy()))
        return result


@torch.inference_mode()
def capture(root, dest, name):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    arch = architecture(root, name)
    net = arch.TAESD(str(root/f"{name}_encoder.pth"), str(root/f"{name}_decoder.pth")).eval()
    z = net.encoder(inputs(root, CALIBRATION))
    direct = {1: SelectCodes("libquartet.so", method="ball", threads=1)}
    plan = Capture()
    dest.mkdir()
    with ThreadPoolExecutor(max_workers=4, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        write("fixed", net, arch, z, dest, name, verify=True,
              fit_method=route("orders", direct, pool), plan=plan)
    tables, blocks, target = (np.vstack(v) for v in zip(*plan.records, strict=True))
    assert tables.shape == (33, 2997) and blocks.shape == (33, 324)
    np.savez_compressed(dest/"sample.npz", tables=tables, blocks=blocks, target=target)


if __name__ == "__main__":
    capture(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
