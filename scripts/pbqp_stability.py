"""Cross different calibration sets with the same generated inputs.

Keep the second, complete shard out of this sensitivity analysis. The
first shard is for development. The replication unit is a fitted file,
not a pixel or a single invocation of a decoder.
"""

import ctypes
from functools import partial
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from pbqp_correlations import correlated
from pbqp_decoder import inputs
from pbqp_expand import prepared
from pbqp_feedback import fit_layer
from pbqp_filter_runtime import configure
from pbqp_flux_columns import pair, subset
from pbqp_generated import mse
from pbqp_packet import load_packet, write_packet
from pbqp_packet_eval import calibrate
from pbqp_preview import architecture
from pbqp_tap_search import fit_switches


def alternatives():
    for key in ("dense", "sparse", "ball"):
        yield key, key, partial(fit_layer, "block", statistics=correlated)
    for mode in ("row", "separate", "descent", "joint"):
        yield mode, "adaptive", partial(fit_switches, mode)


def draws(root):
    paths = sorted(root.glob("*.jpg"))
    assert len(paths) == 200
    chosen = np.random.default_rng(20261227).choice(len(paths), (8, 8), replace=False)
    for ids in chosen:
        files = [paths[i] for i in ids]
        yield {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def rotations():
    from pbqp_recombine import fit
    from pbqp_squares import embed, guided

    def plan(codes, steps, gram, cross, tables, probe):
        return guided(tables, embed(codes, steps, gram, cross, tables), 4)

    yield "ball", "ball", partial(fit_layer, "block", statistics=correlated)
    for key in ("intact", "descent", "exact"):
        yield key, "ball", partial(fit, key, probes=[], planner=plan)


def crossed_interval(errors, keys):
    """Resample files and examples separately. Every comparison stays paired."""
    a = np.asarray(errors, dtype=np.float64)
    assert a.shape == (8, len(keys), 32)
    rng = np.random.default_rng(4171)
    files = rng.integers(8, size=(10000, 8))
    examples = rng.integers(32, size=(10000, 32))
    values = []
    for case in range(len(keys)):
        x = a[:, case, :]
        values.append(x[files[:, :, None], examples[:, None, :]].mean(axis=(1, 2)))
    result = {}
    for i, key in enumerate(keys[:-1]):
        per_file = 1-a[:, -1].mean(1)/a[:, i].mean(1)
        result[key] = dict(gain=float(1-a[:, -1].mean()/a[:, i].mean()),
                           by_fit=per_file.tolist(),
                           wins=int((per_file > 0).sum()),
                           interval=np.quantile(1-values[-1]/values[i], [.025, .975]).tolist())
    return result


@torch.inference_mode()
def main(models, train, dest, mode="switches"):
    policies = {"switches": alternatives, "orders": rotations}[mode]
    keys = [key for key, _, _ in policies()]
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    dest.mkdir(exist_ok=True)
    lib = configure("packet")
    lib.quantize_input.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                                   ctypes.c_int, ctypes.c_int]
    lib.quantize_input.restype = ctypes.c_float
    name = "taef1"
    arch = architecture(models, name)
    net = arch.TAESD(str(models/f"{name}_encoder.pth"), str(models/f"{name}_decoder.pth")).eval()
    table, info = subset()
    indices = np.linspace(8, table.num_rows-1, 64, dtype=int)[::2]
    items = [pair(table, i) for i in indices]
    info["samples"] = [s for _, _, s in items]
    records, errors = [], []
    for group in draws(train):
        z = net.encoder(inputs(train, " ".join(group)))
        trial = {}
        for key, domain, method in policies():
            start = time.perf_counter()
            data, rows, expected = calibrate(net, z, arch.Block, domain, 1, method)
            path = dest/"scratch.bin"
            write_packet(path, name, domain, net.decoder, arch.Block, data)
            assert path.stat().st_size == 524108
            assert torch.equal(load_packet(path, arch, name)(z), expected)
            plan, _ = prepared(path, arch, name, items[0][0], lib, 63, True)
            plan.to(memory_format=torch.channels_last)
            scores = [mse(plan(source).clamp(0, 1), reference) for source, reference, _ in items]
            trial[key] = dict(errors=scores, file_hash=hashlib.sha256(path.read_bytes()).hexdigest(),
                              seconds=time.perf_counter()-start)
            if domain == "adaptive":
                trial[key]["layer_losses"] = [r["costs"] for r in rows]
            elif mode == "orders" and key != "ball":
                trial[key]["layer_losses"] = [dict(local=r["local"], actual=r["actual"],
                                                    strict=r["strict_vs_descent"]) for r in rows]
            path.unlink()
            print(len(records), key, np.mean(scores), trial[key]["seconds"], flush=True)
        records.append(dict(calibration=group, scores=trial))
        errors.append([row["errors"] for row in trial.values()])
    assert len({h for r in records for h in r["calibration"].values()}) == 64
    report = dict(inputs=info, records=records, changes=crossed_interval(errors, keys))
    (dest/"stability.json").write_text(json.dumps(report, allow_nan=False)+"\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:4]), *sys.argv[4:])
