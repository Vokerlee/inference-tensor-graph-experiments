"""Run matrix implementations on both axes of a pretrained ResMLP-12."""

import hashlib
from itertools import product
import json
import math
from pathlib import Path
import sys
import time

import torch
from torch.nn import functional as F
from torchvision.transforms import InterpolationMode
from torchvision.transforms._presets import ImageClassification

from pbqp_decoder import CALIBRATION, HELD_OUT
from pbqp_kernel_plan import chain, plans as mobile_plans
from pbqp_kernel_runtime import images, paired_timings, profile

# A physical TC matrix is coded 0 and CT is coded 1. Variant 2
# quantizes the contiguous reduction axis in the native linear kernel.
OPTIONS = tuple(product(range(3), repeat=3))
TOKEN = (0, 1, 1)
CHANNEL = (0, 1, 0)
SHA = "f1407a5c9dd2dc14f00affb075c3f46002e44e57f70ee1c9214b4448245869d5"


def convert(x, previous, requested):
    return x if previous == requested else x.T.contiguous()


def precision(opt):
    return sum(1 << i for i, k in enumerate(opt) if k == 2)


class Matrix:
    def __init__(self, tensor, key):
        self.w, self.b = tensor[key+".weight"], tensor[key+".bias"]
        scales = self.w.abs().amax(1).clamp_min(1e-12)/127
        weight = torch.quantize_per_channel(self.w, scales, torch.zeros_like(scales, dtype=torch.int64),
                                            0, torch.qint8)
        self.packed = torch.ops.quantized.linear_prepack(weight, self.b)

    def apply(self, x, variant, normal):
        assert x.is_contiguous()
        if variant == 2:
            return torch.ops.quantized.linear_dynamic(x, self.packed, True)
        if variant == normal:
            return F.linear(x, self.w, self.b)
        return torch.addmm(self.b[:, None], self.w, x)


class Block:
    def __init__(self, params):
        self.token = Matrix(params, "linear_tokens")
        self.expand = Matrix(params, "mlp_channels.fc1")
        self.project = Matrix(params, "mlp_channels.fc2")
        self.affine = []
        for j in ("1", "2"):
            tensors = [params["norm"+j+".alpha"], params["norm"+j+".beta"], params["ls"+j]]
            self.affine.append([tuple(v.reshape(1, -1) for v in tensors),
                                tuple(v.reshape(-1, 1) for v in tensors)])

    def run(self, x, opt):
        a, b, c = opt
        source, middle, target = TOKEN[a], CHANNEL[b], CHANNEL[c]
        alpha, beta, scale = self.affine[0][source]
        tokens = self.token.apply(torch.addcmul(beta, alpha, x), a, 1)
        y = torch.addcmul(x, tokens, scale)
        u = convert(y, source, middle)
        alpha, beta, _ = self.affine[1][middle]
        hidden = F.gelu(self.expand.apply(torch.addcmul(beta, alpha, u), b, 0))
        out = self.project.apply(convert(hidden, middle, target), c, 0)
        skip = u if middle == target else convert(y, source, target)
        return torch.addcmul(skip, out, self.affine[1][target][2])

    def reference(self, x):
        a, b, s = self.affine[0][0]
        x = x + s * F.linear(torch.addcmul(b, a, x).T, self.token.w, self.token.b).T
        a, b, s = self.affine[1][0]
        z = F.gelu(F.linear(torch.addcmul(b, a, x), self.expand.w, self.expand.b))
        return x + s * F.linear(z, self.project.w, self.project.b)


class AxisGraph:
    def __init__(self, state):
        self.state = state
        self.blocks = []
        for i in range(12):
            prefix = f"blocks.{i}."
            self.blocks.append(Block({k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}))

    def embed(self, image):
        z = F.conv2d(image, self.state["stem.proj.weight"], self.state["stem.proj.bias"], stride=16)
        return z.flatten(2).transpose(1, 2)[0].contiguous()

    def classify(self, x):
        w = self.state
        z = torch.addcmul(w["norm.beta"], w["norm.alpha"], x).mean(1)
        return F.linear(z, w["head.weight"], w["head.bias"])

    def reference(self, image):
        x = self.embed(image)
        for block in self.blocks:
            x = block.reference(x)
        return self.classify(x)

    def run(self, image, path):
        x, last = self.embed(image), 0
        for b, opt in zip(self.blocks, path, strict=True):
            x = b.run(convert(x, last, TOKEN[opt[0]]), opt)
            last = CHANNEL[opt[2]]
        return self.classify(convert(x, last, 0))

    def profile(self, images):
        x = self.embed(images[0])
        rows = []
        for block in self.blocks:
            xs = [x, x.T.contiguous()]
            target = block.reference(x)
            row = {"transpose": [profile(lambda: v.T.contiguous()) for v in xs], "cost": []}
            for opt in OPTIONS:
                z = xs[TOKEN[opt[0]]]
                output = block.run(z, opt)
                assert output.is_contiguous()
                if precision(opt) == 0:
                    torch.testing.assert_close(convert(output, CHANNEL[opt[2]], 0), target,
                                               rtol=.0005, atol=.0002)
                row["cost"].append(profile(lambda: block.run(z, opt)))
            rows.append(row)
            x = target.contiguous()
        final = profile(lambda z=x.T.contiguous(): z.T.contiguous())
        base = [(0, 0, 0)]*12
        ref = torch.cat([self.run(image, base) for image in images])
        for i, row in enumerate(rows):
            errors = [0.]
            for mask in range(1, 8):
                path = base.copy()
                path[i] = tuple(2 if mask & (1 << j) else 0 for j in range(3))
                y = torch.cat([self.run(image, path) for image in images])
                errors.append(float((y-ref).double().square().mean()))
            row["local"] = errors
        quantum = sum(r["local"][7] for r in rows)/256
        for row in rows:
            row["units"] = [math.ceil(x/quantum) for x in row["local"]]
        return rows, final, quantum


def price(row, prev, opt, free=False):
    cost = row["cost"][OPTIONS.index(opt)]
    return cost if free or prev == TOKEN[opt[0]] else cost+row["transpose"][prev]


def optimize(rows, final, cap, method, fixed=None):
    tables = []
    for i, row in enumerate(rows):
        opts = OPTIONS
        if fixed is not None:
            opts = [o for o in opts if precision(o) == fixed[i]]
        if method == "natural":
            opts = [o for o in opts if o[0] != 0 and o[1] != 1 and o[2] != 1]
        tables.append({p:[(o, CHANNEL[o[2]], row["units"][precision(o)],
                           price(row, p, o, method == "independent")) for o in opts] for p in (0, 1)})
    return chain(tables, 0, (0, 0 if method == "independent" else final), cap)


def totals(rows, final, path):
    cost = spent = prev = 0
    for row, opt in zip(rows, path, strict=True):
        cost += price(row, prev, opt)
        spent += row["units"][precision(opt)]
        prev = CHANNEL[opt[2]]
    return cost + prev*final, spent


def choices(rows, final):
    budget = max(r["units"][7] for r in rows[:2])
    brute = min((time_ns, path) for path in product(OPTIONS, repeat=2)
                for time_ns, used in [totals(rows[:2], final, path)] if used <= budget)
    assert optimize(rows[:2], final, budget, "shared") == brute
    result = {"tc": ((0, 0, 0),)*12, "ct": ((1, 1, 1),)*12,
              "native": ((1, 0, 0),)*12, "quant": ((2, 2, 2),)*12,
              "channel_int8": ((0, 2, 2),)*12}
    full = totals(rows, final, result["quant"])[1]
    for percent in (0, 25, 50, 100):
        cap = full * percent // 100
        for rule in ("shared", "independent", "natural"):
            _, path = optimize(rows, final, cap, rule)
            result[f"{rule}_{percent}"] = path
        freeze = [precision(o) for o in result[f"natural_{percent}"]]
        _, fixed = optimize(rows, final, cap, "shared", freeze)
        result[f"separate_{percent}"] = fixed
        best = totals(rows, final, result[f"shared_{percent}"])[0]
        for rule in ("separate", "independent", "natural"):
            cost, spent = totals(rows, final, result[f"{rule}_{percent}"])
            assert best <= cost and spent <= cap
    return result


@torch.inference_mode()
def main(root, weights, archive, dest):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.quantized.engine = "fbgemm"
    assert hashlib.sha256(weights.read_bytes()).hexdigest() == SHA
    graph = AxisGraph(torch.load(weights, weights_only=True, map_location="cpu"))
    transform = ImageClassification(crop_size=224, resize_size=256, interpolation=InterpolationMode.BICUBIC)
    calibration = list(images(root, CALIBRATION, transform))
    start = time.perf_counter_ns()
    rows, final, quantum = graph.profile(calibration)
    profiled = time.perf_counter_ns()
    candidates = choices(rows, final)
    solved = time.perf_counter_ns()
    test = list(images(root, HELD_OUT, transform))
    reference = torch.cat([graph.reference(image) for image in test])
    unique = list(dict.fromkeys(candidates.values()))
    scores = []
    for path in unique:
        y = torch.cat([graph.run(image, path) for image in test])
        assert torch.isfinite(y).all()
        delta = (y-reference).double()
        count = sum(o.count(2) for o in path)
        if not count:
            torch.testing.assert_close(y, reference, rtol=.001, atol=.003)
        predicted, spent = totals(rows, final, path)
        scores.append(dict(path=path, units=spent, int8=count, predicted_ns=predicted,
                           mse=float(delta.square().mean()), max_abs=float(delta.abs().max()),
                           agreement=int((reference.argmax(1) == y.argmax(1)).sum()), ns=[]))
    result = paired_timings(graph, candidates, test, unique, scores, ("independent", "separate", "natural"))
    result.update(rows=rows, final_ns=final, quantum=quantum, options=OPTIONS,
                  profiling_ns=profiled-start, optimization_ns=solved-profiled, sha256=SHA,
                  images={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir()})
    dest.mkdir(exist_ok=True)
    (dest/"plans.json").write_text(json.dumps(result, allow_nan=False)+"\n")
    # The common chain routine must still reproduce every MobileNetV2 path.
    earlier = json.loads(archive.read_text())
    for name, plan in mobile_plans(earlier["rows"], earlier["final_ns"]).items():
        old = earlier["records"][earlier["names"][name]]["path"]
        assert [list(opt) for opt in plan] == old


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:5]))
