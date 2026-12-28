"""Which part of a residual order transfers to another decoder fit?

Use one earlier order per channel, an earlier layer mean, and a cyclic
mismatch within the current layer. Compare with all groups of up to
four fixed traversals in a published library. Count expansions only.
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
from pbqp_gram import decode
from pbqp_order_race import compare, library, record, run, volumes
from pbqp_order_writer import write
from pbqp_parallel_fits import route
from pbqp_preview import architecture
from pbqp_transfer import producer
from pbqp_volume_trial import Ordered


class Schedule(Ordered):
    def __init__(self, earlier=None):
        super().__init__("volume")
        self.earlier = earlier
        self.fixed = library()
        self.rows = []

    def __call__(self, codes, steps, gram, cross, tables, probe):
        target = super().__call__(codes, steps, gram, cross, tables, probe)
        packet = producer(codes, steps, gram)
        metric, field = decode(tables, packet, "blocks")
        layer = len(self.rows)
        if self.earlier is None:
            score = volumes(metric)
            order = np.argsort(-score, axis=1, kind="stable")
            mean = np.argsort(-score.mean(axis=0), kind="stable")
            row = dict(order=order.tolist(), mean=mean.tolist())
        else:
            row = record(tables, packet, target, self.fixed)
            previous = self.earlier.rows[layer]
            old = np.array(previous["order"])
            mean = np.broadcast_to(previous["mean"], old.shape)
            row["previous"] = run(tables, metric, field, old, target).tolist()
            row["mean"] = run(tables, metric, field, mean, target).tolist()
            row["same_order"] = int(np.all(old == row["order"], axis=1).sum())
            row["digest"] = sha256(target[:, :30].tobytes()).hexdigest()
        self.rows.append(row)
        print("layer", layer, "current" if self.earlier else "previous", flush=True)
        return target


def comparison(earlier, current):
    rows = current.rows
    report = compare(rows)
    reference = np.array([r["volume"] for r in rows])
    assert reference.shape == (33, 64)
    fixed = np.stack([r["counts"] for r in rows], axis=1)
    assert fixed.shape == (32, 33, 64)
    # Favor the controls by allowing a hindsight choice per layer or channel.
    layer_index = fixed.sum(axis=2).argmin(axis=0)
    layer = fixed[layer_index, np.arange(len(rows))]
    frozen = {"previous": np.array([r["previous"] for r in rows]),
              "mean": np.array([r["mean"] for r in rows]),
              "layer_oracle": layer, "mismatched": np.array([r["mismatched"] for r in rows]),
              "best_per_graph": fixed.min(axis=0)}
    pairs = {}
    for key, counts in frozen.items():
        delta = counts-reference
        sorted_delta = np.sort(delta.ravel())
        pairs[key] = dict(total=int(counts.sum()), largest=int(counts.max()),
                          lower=int((delta < 0).sum()), higher=int((delta > 0).sum()),
                          net=int(delta.sum()), losses=int(-np.minimum(delta, 0).sum()),
                          gains=int(np.maximum(delta, 0).sum()),
                          layer_wins=int((delta.sum(axis=1) > 0).sum()),
                          trimmed_net=int(sorted_delta[1:-1].sum()))
        print(key, pairs[key])
    return dict(**report, pairs=pairs, layer_best=layer_index.tolist(),
                identical=sum(r["same_order"] for r in rows),
                library=current.fixed.tolist(), earlier=earlier.rows, current=rows)


@torch.inference_mode()
def main(models, dest, name):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    dest.mkdir()
    arch = architecture(models, name)
    direct = {1: SelectCodes("libquartet.so", method="ball", threads=1)}
    first = Schedule()
    second = Schedule(first)
    source = {}
    with ThreadPoolExecutor(max_workers=4, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        for stage, names, plan in (("earlier", CALIBRATION, first),
                                   ("current", " ".join(HELD_OUT.split()[:8]), second)):
            images = {f: sha256((models/f).read_bytes()).hexdigest() for f in names.split()}
            assert len(set(images.values())) == 8
            if stage == "current":
                assert set(images.values()).isdisjoint(source["earlier"]["images"].values())
            net = arch.TAESD(str(models/f"{name}_encoder.pth"),
                             str(models/f"{name}_decoder.pth")).eval()
            z = net.encoder(inputs(models, names))
            trial = write(stage, net, arch, z, dest, name, verify=True,
                          fit_method=route("orders", direct, pool), plan=plan)
            assert len(plan.rows) == 33
            source[stage] = dict(images=images, file=trial["hash"],
                                 decisions=trial["assignments"], tables=plan.costs.hexdigest())
    report = dict(source=source, **comparison(first, second))
    (dest/"races.json").write_text(json.dumps(report, separators=(",", ":"))+"\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
