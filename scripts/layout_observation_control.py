"""Price observations separately from their effects on execution and predictions."""
from bisect import bisect_left
import gzip
from hashlib import sha256
import json
from pathlib import Path
import random
from time import perf_counter_ns

import torch
from torchvision.datasets import Imagenette

from layout_bands import compile_bands, make_game
from layout_lookahead import offline
from layout_transfer_images import ROOT, calibrate, capture, select, statistic
from layout_transfer_models import MODELS


def static(profile):
    """Minimum over all layouts, implementations and modes, with the last block FP32."""
    states = {profile["start"]: (0, ())}
    for i, row in enumerate(profile["costs"]):
        following = {}
        for k, (m, f) in enumerate(profile["options"]):
            if m and i == len(profile["costs"])-1:
                continue
            for p, (price, path) in states.items():
                option = price + row[k][p], path+(k,)
                following[f] = min(option, following.get(f, option))
        states = following
    return min((v+profile["terminal"][p], path) for p, (v, path) in states.items())


def fixed_table(path):
    return [(False, [(k, i+1 if i+1 < len(path) else None)]*4)
            for i, k in enumerate(path)]


def run(net, image, table, levels, supplied=None):
    state, x = 0, net.start(image)
    bands, route = [], []
    for i, block in enumerate(net.blocks):
        ask, row = table[state]
        cell = 0
        if ask:
            cell = (bisect_left(levels[i], statistic(x)) if supplied is None
                    else supplied[i])
        bands.append(cell)
        k, state = row[cell]
        route.append(k)
        x = block(x, net.options[k][2])
    if net.options[k][1] != net.initial:
        x = net.store(net.restore(x, net.options[k][1]), net.initial)
    return net.finish(x), route, bands


def measure(net, image, tables, levels, order, rng):
    # Replay receives the very same cells as live. The preceding untimed
    # pass determines them and checks equality of all 1000 scores.
    y, path, bins = run(net, image, tables["live"], levels)
    expected = {}
    for key, table in tables.items():
        scores, route, cells = run(net, image, table, levels, bins if key == "replay" else None)
        assert scores.numel() == 1000 and torch.isfinite(scores).all()
        if key in ("eager", "live", "replay"):
            assert route == path and torch.equal(scores, y)
        expected[key] = (scores, route, cells)
    rounds = []
    for _ in range(3):
        rng.shuffle(order)
        elapsed = {}
        for key in order:
            table = tables[key]
            given = bins if key == "replay" else None
            start = perf_counter_ns()
            scores, route, cells = run(net, image, table, levels, given)
            elapsed[key] = perf_counter_ns()-start
            ref, required, values = expected[key]
            assert route == required and cells == values and torch.equal(scores, ref)
        rounds.append(elapsed)
    return path, expected["eager"][2], {k: int(v[0].argmax()) for k, v in expected.items()}, rounds


def study(name, datasets, samples):
    net = MODELS[name](extended=True)
    train, val = datasets
    train.transform = val.transform = net.transform
    train_set, val_set = samples
    images = [train[i][0][None] for _, _, i in train_set]
    print(name, "profiling", flush=True)
    profile = capture(net, images[0], 407)
    game = make_game(profile)
    n = len(game[0])
    fp = offline(*game, (0,)*n)[1]
    ratios, _ = calibrate(net, images, fp)
    levels = [[sorted(col)[j] for j in (49, 74, 89)] for col in zip(*ratios, strict=True)]
    optimum, path = static(profile)
    live = compile_bands(game)[0]["graded"]
    eager = [(any(dst is not None for _, dst in row), row) for _, row in live]
    tables = dict(fp32=fixed_table(fp), static=fixed_table(path),
                  live=live, eager=eager, replay=live)
    info = dict(model=name, weights=net.weights, profile=profile, train=train_set,
                test=val_set, levels=levels, observations=ratios, optimum=optimum,
                static=path, fp32=fp, live=live, repeats=3, preprocess=str(net.transform))
    (ROOT/f"{name}.json").write_text(json.dumps(info, separators=(",", ":"))+"\n")
    order = list(tables)
    rng = random.Random(4713)
    with gzip.GzipFile(ROOT/f"{name}.jsonl.gz", "wb", mtime=0) as out:
        for filename, label, index in val_set:
            result = measure(net, val[index][0][None], tables, levels, order, rng)
            out.write((json.dumps([filename, label, *result], separators=(",", ":"))+"\n").encode())
    print(name, "complete", flush=True)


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
    used = set(select(val, labels, 80))
    held = [item for item in select(val, labels, 90) if item not in used]
    assert len(held) == 100
    samples = select(train, labels, 10), held
    failures = []
    for name in MODELS:
        try:
            study(name, (train, val), samples)
        except Exception as error:
            import traceback
            traceback.print_exc()
            failures.append((name, repr(error)))
    if failures:
        raise RuntimeError(failures)


if __name__ == "__main__":
    main()
