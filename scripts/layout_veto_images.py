"""Compare live common, independent and local programs with frozen prices.

Keep the two most recent price tables for execution. Profile selection
precedes inference. Reuse the primary training thresholds without fitting
to the new 100 train images per class. No test-time teacher pass is used.
"""
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
import random
from statistics import median
from time import perf_counter_ns

import torch
from torchvision.datasets import Imagenette
from torchvision.transforms import InterpolationMode
from torchvision.transforms._presets import ImageClassification

from layout_advice_test import ROOT
from layout_feedback_inference import statistic
from layout_guard_images import TARGETS, validate_targets
from layout_lookahead import evaluate, offline
from layout_upgrade import units
from layout_veto import programs, replay
from pbqp_axis_runtime import AxisGraph, CHANNEL, OPTIONS, SHA, TOKEN, convert, precision


OUT = Path("out")


def pick(images, skip=10):
    counts = Counter()
    paths = sorted(range(len(images)), key=lambda i: str(images._samples[i][0]))
    calibration, test = [], []
    for i in paths:
        path, y = images._samples[i]
        wnid = images.wnids[y]
        assert Path(path).parent.name == wnid
        counts[wnid] += 1
        entry = (i, TARGETS[wnid], Path(path).name)
        if counts[wnid] <= 10:
            calibration.append(entry)
        elif skip < counts[wnid] <= skip+100:
            test.append(entry)
    assert len(calibration) == 100 and len(test) == 1000
    random.Random(1903).shuffle(test)
    return calibration, test


def run(graph, image, blob, levels):
    x = graph.embed(image)
    state = p = votes = 0
    for i, block in enumerate(graph.blocks):
        slot = 6*state
        # Do not charge a test for a forced FP32 block.
        if blob[slot+3] and statistic(x) <= levels[i]:
            votes |= 1 << i
            slot += 3
        k, state = blob[slot+1], blob[slot+2]
        opt = OPTIONS[k]
        x = block.run(convert(x, p, TOKEN[opt[0]]), opt)
        p = CHANNEL[opt[2]]
    return graph.classify(convert(x, p, 0)), votes


def paired(graph, image, game, bundle, timed, pairs, rng):
    jobs = [(key, mode) for key in pairs for mode in ("fixed", "safe")]
    rng.shuffle(jobs)
    results = {k: {} for k in pairs}
    for k, mode in jobs:
        _, votes, _ = timed[k]
        blob = bundle[k.removesuffix("safe")+mode]
        start = perf_counter_ns()
        masks, route = replay(blob, votes)
        y = graph.run(image, [OPTIONS[o] for o in route])
        ns = perf_counter_ns()-start
        assert torch.isfinite(y).all()
        best, _ = offline(*game, masks)
        assert evaluate(*game, masks, route) == best
        if mode == "safe":
            assert torch.equal(timed[k][0], y)
        results[k][mode] = [int(y.argmax()), best, ns]
    for row in results.values():
        assert row["safe"][1] <= row["fixed"][1]
    return results


def bench(graph, levels, images, calibration, order, threads, game, bundle):
    torch.set_num_threads(threads)
    static = {}
    for mode, mask in (("fp32", 0), ("int8", 7)):
        route = offline(*game, [mask]*12)[1]
        static[mode] = [OPTIONS[k] for k in route]
    methods = list(bundle)+list(static)
    (OUT/f"programs-{threads}.json").write_text(json.dumps(
        {k: blob.hex() for k, blob in bundle.items()}, indent=2)+"\n")

    def execute(image, mode):
        if mode in static:
            return graph.run(image, static[mode]), -1
        return run(graph, image, bundle[mode], levels)

    for i, _, _ in calibration[:6]:
        image = images[i][0].unsqueeze(0)
        for key in methods:
            execute(image, key)
    rng = random.Random(1991+threads)
    summary = {k: [] for k in methods}
    with gzip.GzipFile(OUT/f"heldout-{threads}.jsonl.gz", "wb", mtime=0) as stream:
        for index, (i, label, name) in enumerate(order):
            image = images[i][0].unsqueeze(0)
            permutation = list(methods)
            rng.shuffle(permutation)
            timed, data = {}, {}
            for mode in permutation:
                start = perf_counter_ns()
                prediction, votes = execute(image, mode)
                timed[mode] = prediction, votes, perf_counter_ns()-start
            for mode, (scores, votes, ns) in timed.items():
                assert torch.isfinite(scores).all()
                if mode in static:
                    route = [OPTIONS.index(o) for o in static[mode]]
                    masks = [precision(o) for o in static[mode]]
                else:
                    masks, route = replay(bundle[mode], votes)
                best, _ = offline(*game, masks)
                assert best == evaluate(*game, masks, route)
                top = int(scores.argmax())
                data[mode] = [votes, top, best, ns]
                summary[mode].append((int(label == top), sum(map(units, masks)), ns))
            # Keep paired replay separate from live execution. Both methods
            # read the same recorded approvals without calculating a statistic.
            pairs = [k for k in timed if k.endswith("_safe")]
            if pairs:
                data["paired"] = paired(graph, image, game, bundle, timed, pairs, rng)
            stream.write((json.dumps([name, label, data], separators=(",", ":"))+"\n").encode())
            if index % 250 == 0:
                print(threads, "image", index, flush=True)
    for mode, observations in summary.items():
        correct, work, times = zip(*observations)
        print(threads, mode, sum(correct), sum(work), median(times), flush=True)


@torch.inference_mode()
def main(make_programs=programs, skip=10):
    validate_targets()
    OUT.mkdir(exist_ok=True)
    torch.manual_seed(173)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.quantized.engine = "fbgemm"
    path = Path("resmlp.bin")
    assert sha256(path.read_bytes()).hexdigest() == SHA
    graph = AxisGraph(torch.load(path, weights_only=True, map_location="cpu"))
    transform = ImageClassification(crop_size=224, resize_size=256,
                                    interpolation=InterpolationMode.BICUBIC)
    images = Imagenette("pictures", "train", "320px", download=True, transform=transform)
    calibration, order = pick(images, skip)
    metadata = json.loads((ROOT/"labeled"/"training.json").read_bytes())
    assert metadata["classes"] == TARGETS and metadata["sha256"] == SHA
    assert [entry[1:] for entry in metadata["calibration"]] == [list(t[1:]) for t in calibration]
    levels = [sorted(col)[74] for col in zip(*metadata["statistics"], strict=True)]
    (OUT/"heldout.json").write_text(json.dumps(order, indent=2)+"\n")
    for args in reversed(list(make_programs())):
        bench(graph, levels, images, calibration, order, *args)


if __name__ == "__main__":
    main()
