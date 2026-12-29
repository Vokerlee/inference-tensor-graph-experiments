"""Profile, compile and execute a new two-profile deployment on a single host.

The 100 calibration images and 1,000 evaluation images are disjoint.
Only the already selected position 12 is externally vetoed. Report all
costs, including unfavorable or identical schedules.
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

from layout_feedback_inference import references
from layout_guard_images import TARGETS, samples, validate_targets
from layout_lookahead import evaluate, offline
from layout_onboard import prepare
from layout_replay import remeasure
from layout_veto import replay
from layout_veto_images import OUT, run
from pbqp_axis_runtime import AxisGraph, OPTIONS, SHA


def split(images):
    counts = Counter()
    held = []
    for i in sorted(range(len(images)), key=lambda j: str(images._samples[j][0])):
        path, y = images._samples[i]
        key = images.wnids[y]
        assert Path(path).parent.name == key
        counts[key] += 1
        if 710 < counts[key] <= 810:
            held.append((i, TARGETS[key], Path(path).name))
    random.Random(10331).shuffle(held)
    train = list(samples(images))
    assert len(held) == 1000 and len(train) == 100
    return train, held


def capture(graph, images, train, test, levels, threads, game, blobs):
    torch.set_num_threads(threads)
    static = {}
    for mode, mask in (("fp32", 0), ("int8", 7)):
        route = offline(*game, [mask]*12)[1]
        static[mode] = [OPTIONS[k] for k in route]
    methods = list(blobs)+list(static)

    def launch(image, mode):
        if mode in static:
            return graph.run(image, static[mode]), -1
        return run(graph, image, blobs[mode], levels)

    for i, _, _ in train[:6]:
        image = images[i][0].unsqueeze(0)
        for key in methods:
            launch(image, key)
    rng = random.Random(733+threads)
    stats = {k: [] for k in methods}
    with gzip.GzipFile(OUT/f"fresh-{threads}.jsonl.gz", "wb", mtime=0) as stream:
        for i, label, name in test:
            image = images[i][0].unsqueeze(0)
            rng.shuffle(methods)
            timed, rows = {}, {}
            for key in methods:
                start = perf_counter_ns()
                prediction, votes = launch(image, key)
                timed[key] = prediction, votes, perf_counter_ns()-start
            for key, (scores, votes, ns) in timed.items():
                assert torch.isfinite(scores).all()
                if key in static:
                    route = [OPTIONS.index(o) for o in static[key]]
                    masks = [0 if key == "fp32" else 7]*12
                else:
                    masks, route = replay(blobs[key], votes)
                    assert not masks[-1]
                best = offline(*game, masks)[0]
                value = evaluate(*game, masks, route)
                assert value >= best and (key.startswith("greedy") or best == value)
                top = int(scores.argmax())
                rows[key] = [votes, top, value, best, ns]
                stats[key].append((top == label, value > best, ns))
            assert rows["feedback"][2] <= rows["fixed"][2]
            stream.write((json.dumps([name, label, rows], separators=(",", ":"))+"\n").encode())
    for key, rows in stats.items():
        correct, above, ns = zip(*rows)
        print(threads, key, sum(correct), sum(above), median(ns), flush=True)


def save(data):
    (OUT/"fresh.json").write_text(json.dumps(data, indent=1)+"\n")


@torch.inference_mode()
def main():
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
    train, test = split(images)
    inputs = [images[i][0].unsqueeze(0) for i, _, _ in train]
    start = perf_counter_ns()
    stats = [references(graph, x) for x in inputs]
    levels = [sorted(col)[74] for col in zip(*stats, strict=True)]
    data = dict(calibration_ns=perf_counter_ns()-start, calibration=train, test=test,
                stats=stats, levels=levels, prices=[], sha256=SHA)
    for threads in (1, 2):
        torch.set_num_threads(threads)
        start = perf_counter_ns()
        rows, final = remeasure("axis", graph, inputs[0], OPTIONS)
        data["prices"].append(dict(threads=threads, profile_ns=perf_counter_ns()-start,
                                   rows=rows, final_ns=final))
    save(data)
    games, programs, info, ns = prepare(data["prices"])
    print("compile", info, ns, flush=True)
    data.update(compile=info, times_ns=ns,
                programs=[{k: b.hex() for k, b in group.items()} for group in programs])
    save(data)
    for i in (1, 0):
        capture(graph, images, train, test, levels, i+1, games[i], programs[i])


if __name__ == "__main__":
    main()
