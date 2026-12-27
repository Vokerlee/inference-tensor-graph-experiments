"""Profile representation switches and remeasure the selected decoder plans."""

import copy
import json
import random
import statistics
import sys
import time
from pathlib import Path

import torch

from pbqp_decoder import HELD_OUT, inputs

FORMATS = (torch.contiguous_format, torch.channels_last)
REPEATS = 21


def layout(x, index):
    return x.contiguous(memory_format=FORMATS[index])


def measure(operation):
    for _ in range(3):
        operation()
    samples = []
    for _ in range(REPEATS):
        start = time.perf_counter_ns()
        operation()
        samples.append(time.perf_counter_ns() - start)
    return statistics.median(samples)


def profile(stages, start):
    """Include explicit conversion at entry and mandatory NCHW at exit."""
    values = [start]
    for stage in stages:
        values.append(stage[0](values[-1]))
    costs = []
    transitions = []
    for i, x in enumerate(values):
        both = [layout(x, f) for f in range(2)]
        transitions.append([[0 if a == b else measure(lambda: layout(both[a], b))
                             for b in range(2)] for a in range(2)])
        if i < len(stages):
            costs.append([measure(lambda: layout(stages[i][f](both[f]), f))
                          for f in range(2)])
    return costs, transitions


def cost(plan, unary, edges):
    path = (0,) + plan + (0,)
    return sum(row[f] for row, f in zip(unary, plan, strict=True)) + sum(
        edge[a][b] for edge, a, b in zip(edges, path[:-1], path[1:], strict=True)
    )


def optimum(unary, edges):
    frontier = {0: (0, ())}
    for i, row in enumerate(unary):
        frontier = {
            b: min((score + edges[i][a][b] + row[b], path + (b,))
                   for a, (score, path) in frontier.items())
            for b in range(2)
        }
    value, plan = min((score + edges[-1][a][0], path)
                      for a, (score, path) in frontier.items())
    assert value == cost(plan, unary, edges)
    return plan


def refine(plan, unary, edges):
    while True:
        candidates = [plan]
        for i in range(len(plan)):
            for width in (1, 2):
                if i + width <= len(plan):
                    changed = tuple(1 - x for x in plan[i:i+width])
                    candidates.append(plan[:i] + changed + plan[i+width:])
        best = min(candidates, key=lambda x: cost(x, unary, edges))
        if best == plan:
            return plan
        plan = best


def execute(stages, x, plan):
    for stage, f in zip(stages, plan, strict=True):
        x = layout(stage[f](layout(x, f)), f)
    return layout(x, 0)


@torch.inference_mode()
def benchmark(model, images):
    stages = [[copy.deepcopy(layer).to(memory_format=f) for f in FORMATS]
              for layer in model.decoder]
    latents = [model.encoder(image[None]) for image in images]
    unary, edges = profile(stages, latents[0])
    independent = tuple(int(b < a) for a, b in unary)
    plans = {
        "nchw": (0,) * len(stages), "channels_last": (1,) * len(stages),
        "independent": independent, "local": refine(independent, unary, edges),
        "exact": optimum(unary, edges),
    }
    unique = list(dict.fromkeys(plans.values()))
    times = {key: [] for key in unique}
    deviations = {key: 0.0 for key in unique}
    rng = random.Random(2027)
    for x in latents[1:]:
        baseline = model.decoder(x)
        for plan in unique:
            actual = execute(stages, x, plan)
            deviations[plan] = max(deviations[plan], (actual - baseline).abs().max().item())
    for i in range(6 + 63):
        x = latents[1 + i % (len(latents) - 1)]
        rng.shuffle(unique)
        for plan in unique:
            start = time.perf_counter_ns()
            output = execute(stages, x, plan)
            elapsed = time.perf_counter_ns() - start
            del output
            if i >= 6:
                times[plan].append(elapsed)
    report = {}
    for key, plan in plans.items():
        report[key] = dict(plan=plan, estimate_ns=cost(plan, unary, edges),
                           max_abs=deviations[plan], valid=deviations[plan] <= 1e-4,
                           median_ns=statistics.median(times[plan]), times_ns=times[plan])
    return dict(results=report, node_ns=unary, switch_ns=edges)


if __name__ == "__main__":
    root, out = map(Path, sys.argv[1:])
    sys.path.insert(0, str(root.resolve()))
    from taesd import TAESD

    torch.set_num_threads(1)
    out.mkdir(exist_ok=True)
    images = inputs(root, HELD_OUT)
    results = {"torch": torch.__version__, "cpu": next(
        line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("model name"))}
    for name in ("taesd", "taesdxl"):
        net = TAESD(str(root / f"{name}_encoder.pth"), str(root / f"{name}_decoder.pth"))
        results[name] = benchmark(net.eval(), images)
    (out / "layout.json").write_text(json.dumps(results, indent=2) + "\n")
