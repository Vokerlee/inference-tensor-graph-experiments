"""Identify the critical stages of a checked export before optimizing them."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from functools import partial
import json
from pathlib import Path
import sys
from time import perf_counter_ns
from unittest.mock import patch

import torch

import pbqp_recombine as graph
from pbqp_compact import Export
from pbqp_decoder import CALIBRATION, HELD_OUT, inputs
from pbqp_direct import SelectCodes
from pbqp_order_writer import write
from pbqp_parallel_fits import route
from pbqp_preview import architecture


@contextmanager
def observe():
    """Only time disjoint calls from the main thread. Retain all checks."""
    times = Counter()

    def measure(name, fn):
        def call(*args, **kwargs):
            start = perf_counter_ns()
            result = fn(*args, **kwargs)
            times[name] += perf_counter_ns()-start
            return result
        return call

    with ExitStack() as stack:
        for name in ("activation", "correlated", "aligned", "encode", "decode", "byte_grid"):
            stack.enter_context(patch.object(graph, name, measure(name, getattr(graph, name))))
        yield times


def report(record, times):
    phases = dict(times)
    for k in ("proposals", "tables", "setup", "solve"):
        phases[k] = record[k]
    phases["other"] = record["total"]-sum(phases.values())
    assert phases["other"] > 0
    return dict(times=phases, file=record["hash"], assignments=record["assignments"])


@torch.inference_mode()
def measure(models, dest, name):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    dest.mkdir()
    arch = architecture(models, name)
    net = arch.TAESD(str(models/f"{name}_encoder.pth"), str(models/f"{name}_decoder.pth")).eval()
    direct = {1: SelectCodes("libquartet.so", method="ball", threads=1)}
    data = {}
    with ThreadPoolExecutor(max_workers=4, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        fit = partial(route("orders", direct, pool), include_base=True)
        for j, photos in enumerate((CALIBRATION, " ".join(HELD_OUT.split()[:8]))):
            z = net.encoder(inputs(models, photos))
            data[j] = []
            for repetition in range(3):
                with observe() as times:
                    result = write("compact4", net, arch, z, dest, name, fit_method=fit,
                                   plan=Export("compact4", False))
                row = report(result, times)
                data[j].append(row)
                assert row["file"] == data[j][0]["file"]
                assert row["assignments"] == data[j][0]["assignments"]
                print(name, j, repetition, {k: round(v/1e6) for k, v in times.items()},
                      round(result["total"]/1e6), flush=True)
    (dest/"phases.json").write_text(json.dumps(data, indent=2)+"\n")


if __name__ == "__main__":
    measure(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
