"""Compare local controls or all price thresholds on the remaining training filenames.

The control programs and thresholds are specified before reading images. Compare the same mask rule with local versus planned
kernels. Keep all predictions, precision votes and three raw paired times.
"""
import argparse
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
from layout_deploy_validation import reserved
from layout_guard_images import TARGETS, validate_targets
from layout_hand_rules import compare, programs
from layout_lookahead import evaluate, offline
from layout_protect import study
from layout_switch_table import compile_program
from layout_tail_check import cohort, incumbent
from layout_query_images import launch
from layout_veto import replay
from pbqp_axis_runtime import AxisGraph, OPTIONS, SHA


OUT = Path("out")


def last(images):
    ranks = Counter()
    held = []
    for i in sorted(range(len(images)), key=lambda j: str(images._samples[j][0])):
        path, y = images._samples[i]
        key = images.wnids[y]
        ranks[key] += 1
        if ranks[key] > 810:
            held.append((i, TARGETS[key], Path(path).name, ranks[key]))
    assert len(ranks) == 10 and min(ranks.values()) > 810
    assert len(held) == len(images)-8100
    random.Random(3899).shuffle(held)
    return held


def capture(graph, game, blobs, data, train, test, levels):
    fp_route = offline(*game, [0]*12)[1]
    route = [OPTIONS[k] for k in fp_route]

    def run(method, x):
        if method == "fp32":
            return graph.run(x, route), 0, 0
        return launch(graph, x, blobs[method], levels)

    methods = [*blobs, "fp32"]
    for i, _, _ in train[:6]:
        x = data[i][0].unsqueeze(0)
        for key in methods:
            run(key, x)
    rng = random.Random(52314)
    correct = Counter()
    timings = {k: [] for k in methods}
    with gzip.GzipFile(OUT/"final.jsonl.gz", "wb", mtime=0) as stream:
        for i, label, name, rank in test:
            x = data[i][0].unsqueeze(0)
            rows = {}
            for _ in range(3):
                rng.shuffle(methods)
                timed = {}
                for k in methods:
                    start = perf_counter_ns()
                    value = run(k, x)
                    timed[k] = (value, perf_counter_ns()-start)
                for k, ((scores, votes, tests), ns) in timed.items():
                    assert torch.isfinite(scores).all()
                    top = int(scores.argmax())
                    if k == "fp32":
                        masks, path = [0]*12, fp_route
                    else:
                        masks, path = replay(blobs[k], votes)
                    best = offline(*game, masks)[0]
                    price = evaluate(*game, masks, path)
                    assert price >= best
                    summary = [votes, tests, top, price, best]
                    rows.setdefault(k, [*summary, []])
                    assert rows[k][:-1] == summary
                    rows[k][-1].append(ns)
            for k, row in rows.items():
                correct[k] += row[2] == label
                timings[k].append(median(row[-1]))
            assert rows["once"][3] <= rows["fixed"][3]
            assert rows["continued"][3] <= rows["fixed"][3]
            stream.write((json.dumps([name, label, rank, rows], separators=(",", ":"))+"\n").encode())
    for k in timings:
        print("final", k, len(test), correct[k], median(timings[k]),
              round(median(a/b for a, b in zip(timings["fixed"], timings[k], strict=True)), 5))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", choices=("local", "thresholds"), default="local")
    opts = parser.parse_args()
    game, _, controls = study(2)
    if opts.series == "local":
        compare()
        other, blobs = list(programs())[-1]
        assert other == game and controls["fixed"] == blobs["fixed"]
    else:
        games = cohort()
        profile = next(reversed(games))
        assert games[profile] == game
        blobs = {"fixed": controls["fixed"]}
        for allowance in (0, 4074, 13380, 33654, 56056, 72771):
            key = str(allowance) if allowance else "once"
            blobs[key] = compile_program(games, incumbent(), 7, profile, allowance, [12])
    blobs["continued"] = controls["feedback_protected"]
    OUT.mkdir(exist_ok=True)
    (OUT/"tables.json").write_text(json.dumps({k: v.hex() for k, v in blobs.items()})+"\n")
    validate_targets()
    torch.manual_seed(173)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.quantized.engine = "fbgemm"
    path = Path("resmlp.bin")
    assert sha256(path.read_bytes()).hexdigest() == SHA
    graph = AxisGraph(torch.load(path, weights_only=True, map_location="cpu"))
    transform = ImageClassification(crop_size=224, resize_size=256,
                                    interpolation=InterpolationMode.BICUBIC)
    images = Imagenette("pictures", "train", "320px", download=True, transform=transform)
    train, _ = reserved(images)
    data = json.loads((ROOT/"labeled"/"training.json").read_bytes())
    assert data["classes"] == TARGETS and data["sha256"] == SHA
    assert [entry[1:] for entry in data["calibration"]] == [list(t[1:]) for t in train]
    levels = [sorted(col)[74] for col in zip(*data["statistics"], strict=True)]
    capture(graph, game, blobs, images, train, last(images), levels)


if __name__ == "__main__":
    main()
