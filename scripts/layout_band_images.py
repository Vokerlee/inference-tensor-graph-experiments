"""Evaluate the effect of adding partial INT8 and BF16 at unchanged prices."""
from bisect import bisect_left
import gzip
from hashlib import sha256
import json
from pathlib import Path
import random
from statistics import median
import sys
from time import perf_counter_ns

import torch
from torchvision.datasets import Imagenette

from layout_bands import compare_alphabets, compile_bands, make_game
from layout_lookahead import offline
from layout_transfer_images import ROOT, calibrate, capture, select, statistic
from layout_transfer_models import MODELS


def execute(net, image, program, levels):
    x = net.start(image)
    state, route, observations = 0, [], []
    for i, block in enumerate(net.blocks):
        ask, row = program[state]
        cell = 0
        if ask:
            ratio = statistic(x)
            cell = bisect_left(levels[i], ratio)
            observations.append((i, ratio))
        k, state = row[cell]
        route.append(k)
        x = block(x, net.options[k][2])
    if net.options[k][1] != net.initial:
        x = net.store(net.restore(x, net.options[k][1]), net.initial)
    return net.finish(x), route, observations


def cost(profile, route):
    total = 0
    p = profile["start"]
    for row, k in zip(profile["costs"], route, strict=True):
        total += row[k][p]
        p = profile["options"][k][1]
    return total + profile["terminal"][p]


def check(game, profiles, timed):
    data = {}
    reference = cost(profiles[0], timed["fp32"][1])
    for key, (scores, route, tests, elapsed) in timed.items():
        word = [profiles[0]["options"][k][0] for k in route]
        values = [cost(prof, route) for prof in profiles]
        assert values[0] == offline(*game, word)[0] <= reference
        assert torch.isfinite(scores).all() and scores.numel() == 1000
        data[key] = [elapsed, int(scores.argmax()), route, tests, values]
    return data


def study(name, datasets, samples, trials):
    model = MODELS[name](extended=True)
    train, val = datasets
    train.transform = val.transform = model.transform
    train_set, val_set = samples
    images = [train[i][0][None] for _, _, i in train_set]
    print(name, "profiling", flush=True)
    started = perf_counter_ns()
    profiles = [capture(model, images[0], seed) for seed in (293, 923)]
    setup = perf_counter_ns()-started
    game = make_game(profiles[0])
    started = perf_counter_ns()
    tables, feasible = compile_bands(game)
    compilation = perf_counter_ns()-started
    fp = offline(*game, (0,)*len(game[0]))[1]
    ratios, _ = calibrate(model, images, fp)
    levels = [[sorted(col)[j] for j in (49, 74, 89)] for col in zip(*ratios, strict=True)]
    for p in profiles:
        p["menus"] = compare_alphabets(p)
    max_error = 0.
    for image in images[:6]:
        ref = model.reference(image).reshape(-1)
        for key, table in tables.items():
            value, _, _ = execute(model, image, table, levels)
            if key == "fp32":
                torch.testing.assert_close(value.reshape(-1), ref, rtol=.001, atol=.003)
                max_error = max(max_error, float((ref-value.reshape(-1)).abs().max()))
    info = dict(model=name, weights=model.weights, profiles=profiles, feasible=feasible,
                tables=tables, profile_ns=setup, compile_ns=compilation,
                full_error=max_error, preprocess=str(model.transform), levels=levels,
                observations=ratios, train=train_set, test=val_set, repeats=trials)
    (ROOT/f"{name}.json").write_text(json.dumps(info, separators=(",", ":"))+"\n")
    print(name, "peak delay", [[max(data["peak"]) for data in p["menus"].values()]
                               for p in profiles], flush=True)
    rng = random.Random(6873)
    methods = list(tables)
    correct = dict.fromkeys(methods, 0)
    times = {key: [] for key in methods}
    with gzip.GzipFile(ROOT/f"{name}.jsonl.gz", "wb", mtime=0) as out:
        for index, (filename, label, i) in enumerate(val_set):
            image = val[i][0][None]
            repetitions = []
            for _ in range(trials):
                rng.shuffle(methods)
                timed = {}
                for key in methods:
                    start = perf_counter_ns()
                    value, route, tests = execute(model, image, tables[key], levels)
                    ns = perf_counter_ns()-start
                    timed[key] = value, route, tests, ns
                    times[key].append(ns)
                rows = check(game, profiles, timed)
                if repetitions:
                    assert all(rows[k][1:] == repetitions[0][k][1:] for k in rows)
                repetitions.append(rows)
            out.write((json.dumps([filename, label, repetitions], separators=(",", ":"))+"\n").encode())
            for key, row in rows.items():
                correct[key] += int(label == row[1])
            if index % 100 == 0:
                print(name, index, flush=True)
    print(name, [(k, correct[k], median(times[k])) for k in methods], flush=True)


@torch.inference_mode()
def main():
    ROOT.mkdir(exist_ok=True)
    torch.manual_seed(173)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.quantized.engine = "fbgemm"
    raw = Path("imagenet_class_index.json").read_bytes()
    assert sha256(raw).hexdigest() == "a1e7a966a1f601d39e4b43e119b3e7dd4a2ad3ea08cf69847cbaf021013767bc"
    labels = {wnid: int(i) for i, (wnid, _) in json.loads(raw).items()}
    train = Imagenette("pictures", "train", "320px", download=True)
    val = Imagenette("pictures", "val", "320px", download=False)
    full = sys.argv[1:] == ["--full"]
    used = set(select(val, labels, 50))
    held = [item for item in select(val, labels, 80 if full else 51) if item not in used]
    assert len(held) == (300 if full else 10)
    samples = select(train, labels, 10), held
    failures = []
    for name in MODELS:
        try:
            study(name, (train, val), samples, 2 if full else 1)
        except Exception as error:
            import traceback
            traceback.print_exc()
            failures.append((name, repr(error)))
    if failures:
        raise RuntimeError(failures)


if __name__ == "__main__":
    main()
