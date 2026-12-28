"""Run a recoverable stream on the entire Imagenette2-320 validation split.

The current activation may veto INT8 for all three products. The veto
is a workload, not a calibrated accuracy guarantee. The target is the
original 1000-way class index. Timings include the veto and the model,
excluding image loading, transformations, compilation and diagnostics.
"""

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
from torchvision.transforms import InterpolationMode
from torchvision.transforms._presets import ImageClassification

from layout_feedback_inference import references, statistic
from layout_guard import compile_guard
from layout_immediate import compile_immediate
from layout_lookahead import evaluate, offline, transitions
from layout_replay import physical_cost, remeasure
from layout_synthesis import synthesize
from pbqp_axis_runtime import AxisGraph, CHANNEL, OPTIONS, SHA, TOKEN, convert


TARGETS = {
    "n01440764": 0, "n02102040": 217, "n02979186": 482, "n03000684": 491,
    "n03028079": 497, "n03394916": 566, "n03417042": 569, "n03425413": 571,
    "n03445777": 574, "n03888257": 701,
}
METHODS = ("fp32", "int8", "latch", "product", "guard", "greedy")
OUT = Path("out")


def encode(word):
    return sum(int(bool(m)) << i for i, m in enumerate(word))


def validate_targets():
    # Match the ImageNet output index by WordNet ID, independent of the
    # lexical ordering of the ten folders used by the local dataset.
    raw = Path("imagenet_class_index.json").read_bytes()
    assert sha256(raw).hexdigest() == "a1e7a966a1f601d39e4b43e119b3e7dd4a2ad3ea08cf69847cbaf021013767bc"
    labels = {wnid: int(i) for i, (wnid, _) in json.loads(raw).items()}
    assert len(labels) == 1000 and len(TARGETS) == 10
    assert {wnid: labels[wnid] for wnid in TARGETS} == TARGETS


def samples(dataset):
    indices = sorted(range(len(dataset)), key=lambda i: str(dataset._samples[i][0]))
    seen = defaultdict(int)
    for i in indices:
        path, y = dataset._samples[i]
        key = dataset.wnids[y]
        assert Path(path).parent.name == key
        seen[key] += 1
        if dataset._split == "val" or seen[key] <= 10:
            yield i, TARGETS[key], Path(path).name


class Runtime:
    def __init__(self, graph, model, levels):
        self.graph = graph
        self.model = model
        self.game = transitions("axis", model["rows"], model["final_ns"])[:3]
        self.levels = levels
        self.table, self.count = compile_guard(self.game)
        self.blob = self.table.pack()
        self.static = {}
        for m in (0, 7):
            route = offline(*self.game, [m]*12)[1]
            self.static[m] = route, [OPTIONS[k] for k in route]
        result = synthesize([self.game], [[(0,), (0, 7)]]*12)
        self.product = result["plan"]
        self.control = compile_immediate(self.game, self.product)
        assert self.control is not None
        self.greedy = []
        layers, final, _ = self.game
        for i, table in enumerate(layers):
            choices = {}
            for p, row in enumerate(table):
                for m in (0, 7):
                    _, f, k = min((c+(final[f] if i == 11 else 0), f, k) for c, f, k in row[m])
                    choices[p, m] = f, k
            self.greedy.append(choices)

    def start(self, image, mode):
        if mode in ("fp32", "int8"):
            m = 0 if mode == "fp32" else 7
            route, path = self.static[m]
            return self.graph.run(image, path), [m]*12, [m]*12, route
        x = self.graph.embed(image)
        p = state = 0
        stopped = False
        requested, word, route = [], [], []
        for i, block in enumerate(self.graph.blocks):
            # A disabled product slot and a latched FP32 suffix need no test.
            skip = stopped or (mode == "product" and len(self.product[i]) == 1)
            want = 7 if not skip and statistic(x) <= self.levels[i] else 0
            m = want
            if mode in ("latch", "guard"):
                slot = 2*(8*state+m)
                if self.blob[slot] == 255:
                    m = 0
                    slot = 16*state
                k, state = self.blob[slot], self.blob[slot+1]
                if mode == "latch" and m == 0:
                    stopped = True
                f = CHANNEL[OPTIONS[k][2]]
            else:
                policy = self.control if mode == "product" else self.greedy
                f, k = policy[i][p, m]
            opt = OPTIONS[k]
            x = block.run(convert(x, p, TOKEN[opt[0]]), opt)
            p = f
            requested.append(want)
            word.append(m)
            route.append(k)
        return self.graph.classify(convert(x, p, 0)), requested, word, route

    def audit(self, image, mode, result):
        output, asked, word, route = result
        best, plan = offline(*self.game, word)
        value = evaluate(*self.game, word, route)
        path = [OPTIONS[k] for k in route]
        assert value == physical_cost("axis", self.model["rows"], self.model["final_ns"], path)
        assert torch.isfinite(output).all()
        assert all(m <= a for m, a in zip(word, asked, strict=True))
        assert value >= best and (mode == "greedy" or best == value)
        same = int(plan == route)
        equal = -1
        if mode == "guard":
            reference = self.graph.run(image, [OPTIONS[k] for k in plan])
            assert torch.isfinite(reference).all()
            equal = int(torch.equal(output, reference))
            assert equal or not same
        return [encode(asked), encode(word), int(output.argmax()), value, best, same, equal]


def benchmark(graph, train, val, order, thresholds, threads):
    torch.set_num_threads(threads)
    rows, final = remeasure("axis", graph, train[0], OPTIONS)
    model = dict(rows=rows, final_ns=final)
    runtime = Runtime(graph, model, thresholds)
    meta = dict(threads=threads, model=model, levels=thresholds,
                product=runtime.product, packed=runtime.blob.hex(), words=runtime.count)
    (OUT/f"profile-{threads}.json").write_text(json.dumps(meta, indent=2)+"\n")
    for image in train[:6]:
        for mode in METHODS:
            runtime.audit(image, mode, runtime.start(image, mode))
    rng = random.Random(1991+threads)
    stats = {k: [] for k in METHODS}
    with gzip.GzipFile(OUT/f"validation-{threads}.jsonl.gz", "wb", mtime=0) as stream:
        for index, (i, label, name) in enumerate(order):
            image = val[i][0].unsqueeze(0)
            methods = list(METHODS)
            rng.shuffle(methods)
            results = {}
            times = {}
            for method in methods:
                start = perf_counter_ns()
                results[method] = runtime.start(image, method)
                times[method] = perf_counter_ns()-start
            data = {}
            for method in methods:
                row = runtime.audit(image, method, results[method])
                data[method] = row+[times[method]]
                stats[method].append((int(row[2] == label), row[1].bit_count(), times[method]))
            stream.write((json.dumps([name, label, data], separators=(",", ":"))+"\n").encode())
            if index % 500 == 0:
                print(threads, "image", index, flush=True)
    for mode, items in stats.items():
        correct, blocks, ns = zip(*items)
        print(threads, mode, sum(correct), sum(blocks), median(ns), flush=True)


@torch.inference_mode()
def main():
    validate_targets()
    OUT.mkdir(exist_ok=True)
    torch.manual_seed(173)
    torch.set_num_interop_threads(1)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.quantized.engine = "fbgemm"
    path = Path("resmlp.bin")
    assert sha256(path.read_bytes()).hexdigest() == SHA
    graph = AxisGraph(torch.load(path, weights_only=True, map_location="cpu"))
    transform = ImageClassification(crop_size=224, resize_size=256,
                                    interpolation=InterpolationMode.BICUBIC)
    training = Imagenette("pictures", "train", "320px", download=True, transform=transform)
    val = Imagenette("pictures", "val", "320px", transform=transform)
    calibration = list(samples(training))
    order = list(samples(val))
    assert len(calibration) == 100 and len(order) == 3925
    random.Random(777).shuffle(order)
    train = [training[i][0].unsqueeze(0) for i, _, _ in calibration]
    statistics = [references(graph, image) for image in train]
    levels = [sorted(col)[74] for col in zip(*statistics, strict=True)]
    metadata = dict(sha256=SHA, seed=777, classes=TARGETS,
                    calibration=calibration, statistics=statistics,
                    validation=[[name, val.wnids[val._samples[i][1]]] for i, _, name in order])
    (OUT/"training.json").write_text(json.dumps(metadata, indent=2)+"\n")
    for threads in (2, 1):
        benchmark(graph, train, val, order, levels, threads)


if __name__ == "__main__":
    main()
