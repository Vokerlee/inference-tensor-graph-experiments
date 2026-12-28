"""Fit one portable decoder with exact PBQP and audit its rounded costs.

Build orders.so and libquartet.so in the working directory. Inputs are
hash-checked by pbqp_preview. The output directory must not already exist.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from pbqp_decoder import CALIBRATION, inputs
from pbqp_direct import SelectCodes
from pbqp_packet import load_packet, write_packet
from pbqp_packet_eval import calibrate
from pbqp_parallel_fits import route
from pbqp_preview import architecture
from pbqp_recombine import PAIR, ROWS, evaluate, improve
from pbqp_volume import build, run


def surcharge(different):
    """One unit per factor that reads different data than the incumbent."""
    pairs = different[:, PAIR[0], :, None] | different[:, PAIR[1], None, :]
    return np.column_stack((different.reshape(ROWS, -1), pairs.reshape(ROWS, -1)))


def penalty(codes, labels, share_codes):
    if share_codes:
        chosen = np.take_along_axis(codes, labels[:, :, None, None], axis=2)
        changed = (codes != chosen).any(axis=-1)
    else:
        changed = labels[:, :, None] != np.arange(9)
    return surcharge(changed)


def certify(tables, result, guide, order, codes, share_codes):
    """Worst loss of this decision under per-entry errors of at most 1/2.

    Equal code vectors at a site represent the same change to the filter.
    In shared mode every such lookup has one perturbation per factor.
    The alternative mode separates labels even when their codes coincide.
    """
    winner = result[:, 21:30]
    charge = penalty(codes, winner, share_codes)
    adversarial = tables - charge
    np.testing.assert_array_equal(evaluate(adversarial, winner), result[:, 20])
    witness = run(adversarial, guide, order, 4)
    other = witness[:, 21:30]
    adjusted = evaluate(adversarial, other)
    np.testing.assert_array_equal(adjusted, witness[:, 20])
    original = evaluate(tables, other)
    loss = result[:, 20] - adjusted
    if np.any(original < result[:, 20]) or np.any(loss < 0) or np.any(loss > 45):
        raise ArithmeticError("invalid optimum or rounding witness")
    return loss


class Audit:
    def __init__(self, observe=None):
        self.observe = observe
        self.rows = []
        self.assignment = hashlib.sha256()
        self.costs = hashlib.sha256()
        self.extra_ns = 0

    def __call__(self, codes, steps, gram, cross, tables, probe):
        guide, order = build(codes, steps, gram, cross, tables, "volume")
        result = run(tables, guide, order, 4)
        start = time.perf_counter_ns()
        self.assignment.update(result[:, :30].tobytes())
        self.costs.update(tables)
        np.testing.assert_array_equal(evaluate(tables, result[:, 21:30]), result[:, 20])
        local = improve(tables, "pairs", 4, "orders.so")
        if self.observe is not None:
            self.observe(tables, local, result, codes)
        pair = local[:, 20]
        costs = result[:, [0, 10, 20]]
        if not (np.all(costs[:, 0] >= costs[:, 1]) and np.all(costs[:, 1] >= pair)
                and np.all(pair >= costs[:, 2])):
            raise ArithmeticError("inconsistent costs on fixed inputs")
        distinct = certify(tables, result, guide, order, codes, False)
        shared = certify(tables, result, guide, order, codes, True)
        if np.any(shared > distinct):
            raise ArithmeticError("sharing a perturbation enlarged the uncertainty set")
        self.rows.append(dict(vs_intact=(costs[:, 0]-costs[:, 2]).tolist(),
                              vs_single=(costs[:, 1]-costs[:, 2]).tolist(),
                              vs_pairs=(pair-costs[:, 2]).tolist(),
                              label_loss=distinct.tolist(), code_loss=shared.tolist()))
        self.extra_ns += time.perf_counter_ns()-start
        return result

    def report(self):
        if len(self.rows) != 33:
            raise ValueError("unexpected layer count")
        counts = {key: int(sum(np.count_nonzero(row[key]) for row in self.rows))
                  for key in self.rows[0]}
        return dict(graphs=ROWS*len(self.rows), nonzero=counts, audit_ns=self.extra_ns,
                    assignments=self.assignment.hexdigest(), tables=self.costs.hexdigest())


@torch.inference_mode()
def export(inputs_dir, dest, name, *, observe=None):
    if not __debug__:
        raise RuntimeError("run without -O to retain validation")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    arch = architecture(inputs_dir, name)
    net = arch.TAESD(str(inputs_dir/f"{name}_encoder.pth"),
                     str(inputs_dir/f"{name}_decoder.pth")).eval()
    z = net.encoder(inputs(inputs_dir, CALIBRATION))
    direct = {1: SelectCodes("libquartet.so", method="ball", threads=1)}
    plan = Audit(observe)
    dest.mkdir()
    with ThreadPoolExecutor(max_workers=4, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        choose = partial(route("orders", direct, pool), "exact", probes=[], planner=plan,
                         audit=True)
        filters, _, reference = calibrate(net, z, arch.Block, "ball", 1, choose)
    path = dest/f"{name}.bin"
    write_packet(path, name, "ball", net.decoder, arch.Block, filters)
    if path.stat().st_size != 524108 or not torch.equal(load_packet(path, arch, name)(z), reference):
        raise ValueError("reloaded decoder differs from the fit")
    summary = dict(model=name, bytes=path.stat().st_size,
                   sha256=hashlib.sha256(path.read_bytes()).hexdigest(), **plan.report())
    print(json.dumps(summary))
    (dest/"audit.json").write_text(json.dumps(dict(summary=summary, layers=plan.rows))+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs_dir", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("name", choices=("taesd3", "taef1"))
    export(**vars(parser.parse_args()))
