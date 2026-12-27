"""Time complete MobileNetV2 plans, including copies and dynamic quantization."""

import copy
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import median
import sys
import time

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torch.nn.utils import fuse_conv_bn_eval
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

from pbqp_decoder import CALIBRATION, HELD_OUT
from pbqp_kernel_plan import FORMATS, NAMES, plans, total_cost, units

STORAGE = (torch.contiguous_format, torch.channels_last)


def layout(x, index):
    return x.contiguous(memory_format=STORAGE[index])


def images(root, files, transform):
    for name in files.split():
        with Image.open(root/name) as image:
            yield layout(transform(image.convert("RGB")).unsqueeze(0), 1)


def profile(fn):
    for _ in range(3):
        fn()
    samples = []
    for _ in range(21):
        start = time.perf_counter_ns()
        fn()
        samples.append(time.perf_counter_ns()-start)
    return median(samples)


def timed_copies(pair):
    return [profile(lambda: layout(x, 1-i)) for i, x in enumerate(pair)]


class Pointwise:
    def __init__(self, layer, relu):
        self.convs = [copy.deepcopy(layer).to(memory_format=fmt) for fmt in STORAGE]
        self.relu = relu
        self.weight = layer.weight[:, :, 0, 0].contiguous()
        self.bias = layer.bias
        scales = self.weight.abs().amax(1).clamp_min(1e-12)/127
        quantized = torch.quantize_per_channel(self.weight, scales, torch.zeros_like(scales, dtype=torch.int64),
                                               0, torch.qint8)
        self.packed = torch.ops.quantized.linear_prepack(quantized, self.bias)

    def __call__(self, x, k):
        n, c, h, w = x.shape
        assert n == 1 and x.is_contiguous(memory_format=STORAGE[FORMATS[k]])
        if k < 2:
            y = self.convs[k](x)
        elif k == 2:
            y = torch.addmm(self.bias[:, None], self.weight, x.view(c, h*w))
            y = y.view(1, -1, h, w)
        else:
            pixels = x.permute(0, 2, 3, 1).view(h*w, c)
            if k == 3:
                y = F.linear(pixels, self.weight, self.bias)
            else:
                y = torch.ops.quantized.linear_dynamic(pixels, self.packed, True)
            y = y.view(1, h, w, -1).permute(0, 3, 1, 2)
        return F.relu6(y, inplace=True) if self.relu else y


def both(x):
    return [layout(x, f) for f in range(2)]


def measure_pointwise(op, xs):
    times = []
    baseline = op(xs[0], 0)
    for k, storage in enumerate(FORMATS):
        x = xs[storage]
        output = op(x, k)
        assert output.is_contiguous(memory_format=STORAGE[storage])
        if k < 4:
            torch.testing.assert_close(output, baseline, atol=2e-4, rtol=2e-5)
        times.append(profile(lambda: op(x, k)))
    return times


class Block:
    def __init__(self, layer):
        first, depth, conv, bn = layer.conv
        self.expand = Pointwise(fuse_conv_bn_eval(first[0], first[1]), True)
        dw = fuse_conv_bn_eval(depth[0], depth[1])
        self.dw = [copy.deepcopy(dw).to(memory_format=fmt) for fmt in STORAGE]
        self.project = Pointwise(fuse_conv_bn_eval(conv, bn), False)
        self.skip = layer.use_res_connect

    def depth(self, x, k):
        return F.relu6(self.dw[k](x), inplace=True)

    def run(self, x, opt):
        e, d, p = opt
        start = layout(x, FORMATS[e])
        hidden = self.expand(start, e)
        spatial = self.depth(layout(hidden, d), d)
        y = self.project(layout(spatial, FORMATS[p]), p)
        if self.skip:
            # Reuse the materialized input when both consumers want it.
            skip = start if FORMATS[e] == FORMATS[p] else layout(x, FORMATS[p])
            y.add_(skip)
        return y

    def profile(self, x):
        xs = both(x)
        hidden = both(self.expand(xs[1], 1))
        spatial = both(self.depth(hidden[1], 1))
        outputs = both(self.project(spatial[1], 1))
        for k in range(2):
            assert self.depth(hidden[k], k).is_contiguous(memory_format=STORAGE[k])
        return dict(shape=list(x.shape), skip=self.skip, entry=timed_copies(xs),
                    wide=timed_copies(hidden), thin=timed_copies(spatial),
                    expand=measure_pointwise(self.expand, xs),
                    depthwise=[profile(lambda: self.depth(hidden[f], f)) for f in range(2)],
                    project=measure_pointwise(self.project, spatial),
                    add=[profile(lambda: torch.add(outputs[f], xs[f], out=outputs[f]))
                         for f in range(2)] if self.skip else [])


class Graph:
    def __init__(self, model):
        self.head = model.features[:2]
        self.blocks = [Block(layer) for layer in model.features[2:18]]
        self.tail = model.features[18:]
        self.classifier = model.classifier
        self.float_path = [(1, 1, 1)]*len(self.blocks)

    def run(self, image, path):
        x = self.head(image)
        for block, opt in zip(self.blocks, path, strict=True):
            x = block.run(x, opt)
        y = self.tail(layout(x, 1))
        return self.classifier(y.mean((2, 3)))

    def profile(self, calibration):
        x = self.head(calibration[0])
        rows = []
        for b, opt in zip(self.blocks, self.float_path, strict=True):
            rows.append(b.profile(x))
            x = b.run(x, opt)
        final = timed_copies(both(x))[0]
        base = torch.cat([self.run(image, self.float_path) for image in calibration])
        for i, row in enumerate(rows):
            errors = [0.]
            for expand, project in ((1, 4), (4, 1), (4, 4)):
                path = self.float_path.copy()
                path[i] = (expand, 1, project)
                y = torch.cat([self.run(image, path) for image in calibration])
                errors.append(float((y-base).double().square().mean()))
            row["local"] = errors
        quantum = sum(r["local"][3] for r in rows)/256
        assert quantum > 0
        for row in rows:
            row["units"] = [math.ceil(x/quantum) for x in row["local"]]
        return rows, final, quantum


def evaluate(model, graph, choices, samples, rows, final):
    # All choices are frozen. Time each distinct path once per paired round.
    unique = list(dict.fromkeys(choices.values()))
    scores = []
    reference = torch.cat([model(x) for x in samples])
    for path in unique:
        y = torch.cat([graph.run(x, path) for x in samples])
        assert torch.isfinite(y).all()
        delta = (y-reference).double()
        if not any(4 in o for o in path):
            torch.testing.assert_close(y, reference, atol=.002, rtol=.0005)
        scores.append(dict(path=path, units=units(rows, path),
                           int8=sum(o.count(4) for o in path),
                           predicted_ns=total_cost(rows, final, path),
                           extra_ns=total_cost(rows, final, path, "duplicate")-total_cost(rows, final, path),
                           mse=float(delta.square().mean()), max_abs=float(delta.abs().max()),
                           agreement=int((reference.argmax(1) == y.argmax(1)).sum()), ns=[]))
    return paired_timings(graph, choices, samples, unique, scores,
                          ("separate", "independent", "duplicate", "nhwc"))


def paired_timings(graph, choices, samples, unique, scores, controls):
    rng = random.Random(72041)
    indices = list(range(len(unique)))
    for r in range(-4, 50):
        rng.shuffle(indices)
        image = samples[r % len(samples)]
        for idx in indices:
            start = time.perf_counter_ns()
            graph.run(image, unique[idx])
            elapsed = time.perf_counter_ns()-start
            if r >= 0:
                scores[idx]["ns"].append(elapsed)
    names = {name:unique.index(path) for name, path in choices.items()}
    for record in scores:
        record["median_ms"] = median(record["ns"])*1e-6
    ratios = {}
    ix = np.random.default_rng(59123).integers(0, 50, (10000, 50))
    for p in (0, 25, 50, 100):
        joint = np.array(scores[names[f"shared_{p}"]]["ns"])
        for control in controls:
            key = f"{control}_{p}"
            ratio = np.array(scores[names[key]]["ns"])/joint
            ratios[key] = dict(paired=float(np.median(ratio)),
                               interval=np.quantile(np.median(ratio[ix], 1), [.025, .975]).tolist())
    return dict(names=names, records=scores, ratios=ratios)


@torch.inference_mode()
def main(root, dest):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.quantized.engine = "fbgemm"
    torch.manual_seed(802)
    dest.mkdir(exist_ok=True)
    spec = MobileNet_V2_Weights.IMAGENET1K_V2
    model = mobilenet_v2(weights=spec).eval().to(memory_format=torch.channels_last)
    graph = Graph(model)
    calibration = list(images(root, CALIBRATION, spec.transforms()))
    start = time.perf_counter_ns()
    rows, final, quantum = graph.profile(calibration)
    profiled = time.perf_counter_ns()
    choices = plans(rows, final)
    solved = time.perf_counter_ns()
    assert len(rows) == 16 and len(calibration) == 8
    test = list(images(root, HELD_OUT, spec.transforms()))
    assert len(test) == 10
    result = evaluate(model, graph, choices, test, rows, final)
    checkpoint = Path(torch.hub.get_dir())/"checkpoints"/spec.url.rsplit("/", 1)[1]
    result.update(rows=rows, final_ns=final, quantum=quantum, options=NAMES,
                  profiling_ns=profiled-start, optimization_ns=solved-profiled, url=spec.url,
                  sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                  images={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir()})
    (dest/"plans.json").write_text(json.dumps(result, allow_nan=False)+"\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:3]))
