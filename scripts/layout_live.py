"""Chronological profile holdout with real streamed CPU kernels, no test refits."""

import hashlib
import json
from pathlib import Path
import time

import torch

from layout_chronology import panel
from layout_lookahead import load_profile
from layout_replay import inputs, remeasure
from layout_table import Dispatcher


def run_stream(graph, image, options, blob, record):
    """The model iterates the generator, consuming only the masks needed so far."""
    dispatch = Dispatcher(blob)
    ids = []

    def stream():
        for i, mask in enumerate(record["word"]):
            for k in dispatch.feed(mask):
                assert i == min(len(ids)+dispatch.h, dispatch.n-1)
                ids.append(k)
                yield options[k]

    y = graph.run(image, stream())
    assert ids == record["kernels"]
    repeated = graph.run(image, tuple(options[k] for k in ids))
    assert torch.equal(y, repeated) and torch.isfinite(y).all()
    return hashlib.sha256(y.contiguous().numpy().tobytes()).hexdigest()


@torch.inference_mode()
def main():
    torch.set_num_interop_threads(1)
    torch.backends.quantized.engine = "fbgemm"
    torch.manual_seed(802)
    dest = Path("out")
    dest.mkdir(exist_ok=True)
    for name in ("mobile", "axis"):
        torch.set_num_threads(1)
        previous = load_profile(name)
        archive, mask, options = previous[3:6]
        graph, calibration, test = inputs(name, archive)
        for workers in (1, 2):
            stem = f"{name}-{workers}"
            torch.set_num_threads(workers)
            raw = dict(source=previous[-1], model=name, threads=workers, captures=[])
            for j in range(6):
                before = time.perf_counter_ns()
                rows, last = remeasure(name, graph, calibration, options)
                raw["captures"].append(dict(rows=rows, final_ns=last,
                                            elapsed_ns=time.perf_counter_ns()-before))
                print(stem, "capture", j+1, flush=True)
            blob, result = panel(name, workers, raw["captures"])
            raw["analysis"] = result
            probes = result["design"]+[trial["table"] for trial in result["tests"]]
            raw["outputs"] = []
            for rec in probes:
                assert list(map(mask, (options[i] for i in rec["kernels"]))) == list(rec["word"])
                raw["outputs"].append([run_stream(graph, image, options, blob, rec)
                                       for image in test])
            (dest/f"{stem}.json").write_text(json.dumps(raw, allow_nan=False, indent=2)+"\n")
            print(stem, len(probes)*len(test), "matching stream replays", flush=True)


if __name__ == "__main__":
    main()
