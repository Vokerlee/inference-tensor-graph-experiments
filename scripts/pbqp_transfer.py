"""Verify compact residual transfer over all channel graphs on replacement inputs.

Only the producer may access filters and calibration matrices. The consumer
receives the original PBQP tables and 324 signed integers per graph.
"""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch

from pbqp_decoder import CALIBRATION, HELD_OUT, inputs
from pbqp_direct import SelectCodes
from pbqp_gram import LABELS, SIZE, TRIANGLE, WIDTH, decode, triangular
from pbqp_order_writer import write
from pbqp_parallel_fits import route
from pbqp_preview import architecture
from pbqp_recombine import CHANNELS, ROWS, TAPS, UNITS, evaluate
from pbqp_volume import permutation, run
from pbqp_volume_trial import Ordered


def producer(codes, steps, gram):
    """Reuse all cross-position terms from the already transmitted graph."""
    weights = codes*steps.double().numpy().reshape(ROWS, TAPS, 1, 1)
    delta = weights[:, :, 1:]-weights[:, :, :1]
    h = gram.reshape(TAPS, CHANNELS, TAPS, CHANNELS)
    packet = np.empty((ROWS, TAPS, len(TRIANGLE[0])), np.int64)
    for i in range(TAPS):
        local = delta[:, i]
        values = (local@h[i, :, i, :])@local.swapaxes(-1, -2)
        scaled = np.rint(2*UNITS*values[:, *TRIANGLE])
        if not np.isfinite(scaled).all() or np.abs(scaled).max() >= 2**52:
            raise ValueError("outside packet range")
        packet[:, i] = scaled
    return packet.reshape(ROWS, -1)


def consumer(tables, packet):
    """Choose an order and build the corrected integer factor from the packet."""
    assert tables.shape == (ROWS, TAPS*LABELS + 36*LABELS**2)
    assert packet.shape == (ROWS, 324)
    assert tables.dtype == packet.dtype == np.int64
    metric, field = decode(tables, packet, "blocks")
    order = permutation(metric, "volume")
    columns = (order[:, :, None]*WIDTH + np.arange(WIDTH)).reshape(ROWS, SIZE)
    batch = np.arange(ROWS)
    metric = metric[batch[:, None, None], columns[:, :, None], columns[:, None, :]]
    field = field[batch[:, None], columns]
    guide, shifted = triangular(tables, metric, field)
    result = run(tables, guide, order, 4)
    for offset in (0, 10, 20):
        labels = result[:, offset+1:offset+10]
        assert labels.min() >= 0 and labels.max() < LABELS
        np.testing.assert_array_equal(evaluate(tables, labels), result[:, offset])
    return result, shifted


class Transfer(Ordered):
    def __init__(self):
        super().__init__("volume")
        self.layers = []
        self.digest = sha256()

    def __call__(self, codes, steps, gram, cross, tables, probe):
        direct = super().__call__(codes, steps, gram, cross, tables, probe)
        packet = producer(codes, steps, gram)
        self.digest.update(packet)
        result, shifted = consumer(tables, packet)
        np.testing.assert_array_equal(direct[:, :30], result[:, :30])
        self.layers.append(dict(shifted=shifted, direct=direct[:, 30].tolist(),
                                packet=result[:, 30].tolist(),
                                digest=sha256(result[:, :30].tobytes()).hexdigest()))
        return result


@torch.inference_mode()
def main(models, dest, name):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    dest.mkdir()
    arch = architecture(models, name)
    net = arch.TAESD(str(models/f"{name}_encoder.pth"), str(models/f"{name}_decoder.pth")).eval()
    names = " ".join(HELD_OUT.split()[:8])
    images = {f: sha256((models/f).read_bytes()).hexdigest() for f in names.split()}
    old = {sha256((models/f).read_bytes()).hexdigest() for f in CALIBRATION.split()}
    assert len(set(images.values())) == 8 and old.isdisjoint(images.values())
    z = net.encoder(inputs(models, names))
    direct = {1: SelectCodes("libquartet.so", method="ball", threads=1)}
    plan = Transfer()
    with ThreadPoolExecutor(max_workers=4, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        trial = write("volume", net, arch, z, dest, name, verify=True,
                      fit_method=route("orders", direct, pool), plan=plan)
    assert len(plan.layers) == 33
    direct = np.array([row["direct"] for row in plan.layers])
    packet = np.array([row["packet"] for row in plan.layers])
    assert direct.shape == packet.shape == (33, ROWS)
    report = dict(images=images, file=trial["hash"], records=trial["assignments"],
                  tables=plan.costs.hexdigest(), packets=plan.digest.hexdigest(),
                  direct=int(direct.sum()), packet=int(packet.sum()),
                  more=int((packet > direct).sum()), less=int((packet < direct).sum()),
                  largest_increase=int((packet-direct).max()),
                  largest_decrease=int((direct-packet).max()),
                  shifted=sum(row["shifted"] for row in plan.layers))
    print(report)
    (dest/"transfer.json").write_text(json.dumps(dict(**report, layers=plan.layers))+"\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
