"""Cross-architecture dispatch experiment at batch one on CPU."""
import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import random
from statistics import median
from time import perf_counter_ns

import torch
from torchvision.datasets import Imagenette

from layout_lookahead import evaluate, offline
from layout_transfer import compile_trial, describe, immediate_route, local_rule, make_game
from layout_transfer_models import MODELS
from pbqp_kernel_runtime import profile


ROOT = Path("out")


def select(dataset, labels, count):
    by_class = defaultdict(list)
    for i, (path, target) in enumerate(dataset._samples):
        wnid = dataset.wnids[target]
        assert Path(path).parent.name == wnid
        by_class[wnid].append((Path(path).name, labels[wnid], i))
    assert len(by_class) == 10
    records = [row for key in sorted(by_class) for row in sorted(by_class[key])[:count]]
    assert len(records) == 10*count
    random.Random(834).shuffle(records)
    return records


def statistic(x):
    return float(x.abs().max()/x.square().mean().sqrt())


def capture(net, image, seed):
    """Time complete candidates on identical logical inputs in both layouts."""
    rng = random.Random(seed)
    options = [(m, exit_id) for m, exit_id, _ in net.options]
    x = net.start(image)
    prices, dimensions, errors = [], [], []
    for run in net.blocks:
        states = [net.store(x, p) for p in (0, 1)]
        reference = net.restore(run(states[0], net.options[0][2]), options[0][1])
        dimensions.append(list(x.shape))
        costs = [[0, 0] for _ in options]
        max_error = 0.
        jobs = [(k, p) for k in range(len(options)) for p in (0, 1)]
        rng.shuffle(jobs)
        for k, p in jobs:
            mask, f, variant = net.options[k]
            result = run(states[p], variant)
            logical = net.restore(result, f)
            assert result.stride() == net.store(logical, f).stride()
            assert torch.isfinite(logical).all()
            if mask == 0:
                torch.testing.assert_close(logical, reference, atol=1e-3, rtol=2e-4)
                max_error = max(max_error, float((logical-reference).abs().max()))
            costs[k][p] = profile(lambda: run(states[p], variant))
        prices.append(costs)
        errors.append(max_error)
        x = reference
    terminal = [0, 0]
    other = net.store(x, 1-net.initial)
    terminal[1-net.initial] = profile(lambda: net.store(net.restore(other, 1-net.initial), net.initial))
    return dict(options=options, costs=prices, shapes=dimensions, error=errors,
                start=net.initial, terminal=terminal, seed=seed)


def calibrate(net, images, fp_route):
    values = []
    for image in images:
        x = net.start(image)
        ratios = []
        for run, k in zip(net.blocks, fp_route, strict=True):
            ratios.append(statistic(x))
            x = run(x, net.options[k][2])
        values.append(ratios)
    return values, [sorted(col)[74] for col in zip(*values, strict=True)]


def policies(game):
    n = len(game[0])
    plan, policy = compile_trial(game)
    info = {"fp32": (0,)*n, "fixed": plan["fixed"], "extra": plan["extra"][1],
            "always": plan["alternate"]}
    programs = {}
    local = local_rule(game)
    for name, word in info.items():
        path = offline(*game, word)[1]
        programs[name] = [(m, k, None) for m, k in zip(word, path, strict=True)]
    for name, rule in (("local", local), ("compiled", policy), ("aggressive", local)):
        programs[name] = []
        for i, m in enumerate(plan["fixed"]):
            ask = i < n-1 if name == "aggressive" else i == plan["site"]
            programs[name].append((None if ask else m, None, rule[i]))
    for key in ("fixed", "alternate"):
        plan[key+"_route"] = immediate_route(game, policy, plan[key])
    return plan, programs


def execute(net, image, program, levels):
    x, p = net.start(image), net.initial
    route = []
    for i, (request, k, table) in enumerate(program):
        if request is None:
            request = int(statistic(x) <= levels[i])
        if k is None:
            p, k = table[p, request]
        else:
            p = net.options[k][1]
        route.append(k)
        x = net.blocks[i](x, net.options[k][2])
    if p != net.initial:
        x = net.store(net.restore(x, p), net.initial)
    return net.finish(x), route


def record(net, profiles, timed):
    data = {}
    for name, (y, route, ns) in timed.items():
        assert y.numel() == 1000 and torch.isfinite(y).all()
        costs = []
        for prof in profiles:
            p, amount = net.initial, 0
            for row, k in zip(prof["costs"], route, strict=True):
                amount += row[k][p]
                p = net.options[k][1]
            costs.append(amount+prof["terminal"][p])
        data[name] = [ns, int(y.argmax()), route, costs]
    assert data["compiled"][3][0] <= data["fixed"][3][0]
    return data


def study(name, train, val, samples, trials):
    started = perf_counter_ns()
    model = MODELS[name]()
    train.transform = val.transform = model.transform
    train_set, val_set = samples
    images = [train[i][0][None] for _, _, i in train_set]
    print(name, "profiling", flush=True)
    ready = perf_counter_ns()
    first = capture(model, images[0], 193)
    profiled = perf_counter_ns()
    game = make_game(first)
    plan, programs = policies(game)
    planned = perf_counter_ns()
    ratios, levels = calibrate(model, images, [k for _, k, _ in programs["fp32"]])
    calibrated = perf_counter_ns()
    profiles = [first, capture(model, images[0], 823)]
    elapsed = dict(load=ready-started, profile=profiled-ready, plan=planned-profiled,
                   calibrate=calibrated-planned)
    for item in profiles:
        item["lookahead"] = describe(make_game(item))
    paths = {}
    for key in ("fixed", "alternate"):
        route = plan[key+"_route"]
        paths[key] = evaluate(*game, plan[key], route)
        assert paths[key] == plan[key+"_ns"]
    rng = random.Random(4813)
    methods = list(programs)
    diffs = []
    for image in images[:6]:
        native = model.reference(image).reshape(-1)
        for key in methods:
            y, _ = execute(model, image, programs[key], levels)
            if key == "fp32":
                torch.testing.assert_close(y.reshape(-1), native, rtol=.001, atol=.003)
                diffs.append(float((native-y.reshape(-1)).abs().max()))
    print(name, "timing", plan, "FP32 max error", max(diffs), flush=True)
    info = dict(model=name, weights=model.weights, profiles=profiles, schedule=plan,
                stages_ns=elapsed, full_errors=diffs, preprocess=str(model.transform),
                levels=levels, observations=ratios, train=train_set, test=val_set, repeats=trials)
    (ROOT/f"{name}.json").write_text(json.dumps(info, separators=(",", ":"))+"\n")
    times = defaultdict(list)
    correct = defaultdict(int)
    with gzip.GzipFile(ROOT/f"{name}.jsonl.gz", "wb", mtime=0) as out:
        for index, (filename, label, i) in enumerate(val_set):
            image = val[i][0][None]
            repetitions = []
            for _ in range(trials):
                rng.shuffle(methods)
                timed = {}
                for key in methods:
                    start = perf_counter_ns()
                    scores, route = execute(model, image, programs[key], levels)
                    ns = perf_counter_ns()-start
                    timed[key] = scores, route, ns
                    times[key].append(ns)
                rows = record(model, profiles, timed)
                if repetitions:
                    assert all(rows[k][1:] == repetitions[0][k][1:] for k in rows)
                repetitions.append(rows)
            for key, row in rows.items():
                correct[key] += int(label == row[1])
            out.write((json.dumps([filename, label, repetitions], separators=(",", ":"))+"\n").encode())
            if index % 100 == 0:
                print(name, index, flush=True)
    print(name, [(k, correct[k], median(times[k])) for k in methods], flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    args = parser.parse_args()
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
    samples = select(train, labels, 10), select(val, labels, 50 if args.full else 1)
    failures = []
    for name in args.models:
        try:
            study(name, train, val, samples, 3 if args.full else 1)
        except Exception as error:
            import traceback
            traceback.print_exc()
            failures.append((name, repr(error)))
    if failures:
        raise RuntimeError(failures)


if __name__ == "__main__":
    main()
