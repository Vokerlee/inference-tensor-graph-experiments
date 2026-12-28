"""What does exact PBQP fitting cost compared with pair descent?

Time each writer on its own trajectory. Separately replay one layer at a
time with fixed inputs to check transfer of the local objective, keeping
the downstream state on the original trajectory.
"""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
import hashlib
import json
from pathlib import Path
import random
from statistics import median
import sys

import numpy as np
import torch
import torch.nn.functional as F

from pbqp_codecs import activation, kernels
from pbqp_decoder import CALIBRATION, HELD_OUT, inputs
from pbqp_direct import SelectCodes
from pbqp_order_writer import Planner, write
from pbqp_packet import load_packet
from pbqp_packet_eval import calibrate
from pbqp_parallel_fits import route
from pbqp_preview import architecture
from pbqp_recombine import ROWS, improve
from pbqp_volume import build, run
from pbqp_volume_trial import Ordered


MODES = ("pairs", "volume")
TEST = " ".join(HELD_OUT.split()[:8])


def bank(codes, steps, result):
    chosen = codes[np.arange(ROWS)[:, None], np.arange(9), result[:, 21:30]]
    values = torch.from_numpy(chosen).float()*steps.float().reshape(ROWS, 9, 1)
    return kernels(values)


class Observe:
    """Trace both alternatives, but pass only the designated one downstream."""

    def __init__(self, mode):
        self.mode = mode
        self.banks = []
        self.assignment = hashlib.sha256()

    def __call__(self, codes, steps, gram, cross, tables, probe):
        guide, order = build(codes, steps, gram, cross, tables, "volume")
        exact = run(tables, guide, order, 4)
        pair = improve(tables, "pairs", 4, "orders.so")
        savings = pair[:, 20]-exact[:, 20]
        assert np.all(savings >= 0)
        self.banks.append((bank(codes, steps, pair), bank(codes, steps, exact), savings))
        selected = pair if self.mode == "pairs" else exact
        self.assignment.update(selected[:, :30].tobytes())
        return selected


def local_loss(net, block, z, observer, reload, fitting):
    """Only the fixed trajectory reaches the next layer. No test image is fitted."""
    rows = []

    def step(program, layer, dense, current, skip, pos, domain, sweeps, solver):
        pair, exact, savings = observer.banks[len(rows)]
        x = activation(current, pos != 0).double()
        target = F.conv2d(dense.double(), layer.weight.double(), padding=1)
        if pos == 4:
            target -= skip

        def loss(filters):
            predicted = F.conv2d(x, filters.double(), padding=1)
            return (predicted-target).square().mean((2, 3))

        pair_loss, exact_loss = loss(pair), loss(exact)
        difference = (pair_loss-exact_loss).mean(0).numpy()
        if fitting:
            # At most 45 different table lookups per filter. Allow also
            # 1e-10 absolute error for independent float64 evaluation.
            np.testing.assert_allclose(difference, savings/1e12, rtol=1e-8, atol=1.45e-10)
        miss = savings > 0
        changed = (pair != exact).flatten(1).any(1).numpy()
        assert np.all(changed[miss])
        rows.append(dict(misses=np.flatnonzero(miss).tolist(), gaps=savings[miss].tolist(),
                         changed=int(changed.sum()),
                         pair=pair_loss[:, miss].tolist(), exact=exact_loss[:, miss].tolist()))
        return (pair if observer.mode == "pairs" else exact), {}, None

    _, _, output = calibrate(net, z, block, "ball", 1, step)
    assert len(rows) == 33 and torch.equal(output, reload(z))
    return rows


def examine(net, block, train, test, fit, dest, name, mode, arch, reference):
    observer = Observe(mode)
    forward = partial(fit, "exact", probes=[], planner=observer, audit=False)
    _, _, result = calibrate(net, train, block, "ball", 1, forward)
    assert observer.assignment.hexdigest() == reference["assignments"]
    reload = load_packet(dest/(mode+".bin"), arch, name)
    assert torch.equal(result, reload(train))
    rows = {}
    for key, z in (("train", train), ("other", test)):
        rows[key] = local_loss(net, block, z, observer, reload, key == "train")
    return rows


def summary(rows):
    for phase in ("train", "other"):
        data = rows[phase]
        a, b = [np.hstack([np.array(row[key]) for row in data]) for key in ("pair", "exact")]
        assert a.shape == b.shape and a.shape[0] == 8
        delta = (a-b).mean(0)
        assert np.all(a.mean(0) > 0)
        gain = 100*delta/a.mean(0)
        print(phase, len(gain), "median percent", median(gain), "wins", (gain > 0).sum(),
              "losses", (gain < 0).sum(), "per-image median", np.median((a-b), axis=1))


@torch.inference_mode()
def main(models, dest, name):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    dest.mkdir()
    arch = architecture(models, name)
    net = arch.TAESD(str(models/f"{name}_encoder.pth"), str(models/f"{name}_decoder.pth")).eval()
    photos = {k: {p: hashlib.sha256((models/p).read_bytes()).hexdigest() for p in names.split()}
              for k, names in (("train", CALIBRATION), ("other", TEST))}
    assert len(set(photos["train"].values()) | set(photos["other"].values())) == 16
    train = net.encoder(inputs(models, CALIBRATION))
    direct = {1: SelectCodes("libquartet.so", method="ball", threads=1)}
    records, checks = [], {}
    report = dict(model=name, images=photos, times=records)
    orders = [MODES, MODES[::-1]]*6
    random.Random(127191).shuffle(orders)
    with ThreadPoolExecutor(max_workers=4, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        fit = route("orders", direct, pool)
        for i, order in enumerate([MODES]+orders):
            row = {}
            for mode in order:
                planner = Planner("pairs") if mode == "pairs" else Ordered("volume")
                rec = write(mode, net, arch, train, dest, name, verify=(i == 0),
                            fit_method=fit, plan=planner)
                key = rec["assignments"], rec["hash"]
                assert checks.setdefault(mode, key) == key
                row[mode] = rec
            print(name, i, *(round(row[m]["total"]/1e9, 3) for m in MODES), flush=True)
            records.append(row)
            (dest/"premium.json").write_text(json.dumps(report, indent=2)+"\n")
            if i == 0:
                test = net.encoder(inputs(models, TEST))
                for mode in MODES:
                    print(name, mode, flush=True)
                    cases = examine(net, arch.Block, train, test, fit, dest, name, mode, arch, row[mode])
                    summary(cases)
                    (dest/(mode+".json")).write_text(json.dumps(cases)+"\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
