"""Cross-check profile-dependent dispatch tables on actual batch-one inference."""

import hashlib
import json
from pathlib import Path
import random
from statistics import median
import time

import torch
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2
from torchvision.transforms import InterpolationMode
from torchvision.transforms._presets import ImageClassification

from layout_lookahead import compile_policy, dispatch, evaluate, load_profile, offline, transitions, witness
from pbqp_axis_runtime import AxisGraph, CHANNEL, SHA, TOKEN, convert, price
from pbqp_kernel_plan import total_cost
from pbqp_decoder import CALIBRATION, HELD_OUT
from pbqp_kernel_runtime import Graph, both, images, profile, timed_copies


def inputs(name, archived):
    root = Path("inputs")
    if name == "mobile":
        spec = MobileNet_V2_Weights.IMAGENET1K_V2
        model = mobilenet_v2(weights=spec).eval().to(memory_format=torch.channels_last)
        path = Path(torch.hub.get_dir())/"checkpoints"/spec.url.rsplit("/", 1)[1]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == archived["sha256"]
        graph, transform = Graph(model), spec.transforms()
    else:
        path = Path("resmlp.bin")
        assert hashlib.sha256(path.read_bytes()).hexdigest() == SHA == archived["sha256"]
        graph = AxisGraph(torch.load(path, weights_only=True, map_location="cpu"))
        transform = ImageClassification(crop_size=224, resize_size=256,
                                        interpolation=InterpolationMode.BICUBIC)
    assert all(hashlib.sha256((root/key).read_bytes()).hexdigest() == digest
               for key, digest in archived["images"].items())
    return graph, next(images(root, CALIBRATION, transform)), list(images(root, HELD_OUT, transform))


def remeasure(name, graph, image, options):
    rows = []
    if name == "mobile":
        x = graph.head(image)
        for block, opt in zip(graph.blocks, graph.float_path, strict=True):
            rows.append(block.profile(x))
            x = block.run(x, opt)
        return rows, timed_copies(both(x))[0]
    x = graph.embed(image)
    for block in graph.blocks:
        views = (x, x.T.contiguous())
        target = block.reference(x)
        row = dict(transpose=[profile(lambda: z.T.contiguous()) for z in views], cost=[])
        for opt in options:
            z = views[TOKEN[opt[0]]]
            if 2 not in opt:
                torch.testing.assert_close(convert(block.run(z, opt), CHANNEL[opt[2]], 0),
                                           target, rtol=.0005, atol=.0002)
            row["cost"].append(profile(lambda: block.run(z, opt)))
        rows.append(row)
        x = target.contiguous()
    return rows, profile(lambda z=x.T.contiguous(): z.T.contiguous())


def synthesize(tables):
    layers, exit_cost, start = tables[:3]
    for h in range(4):
        policy = compile_policy(layers, exit_cost, start, h)
        if policy:
            return h, policy
    return None, None


def greedy(tables, word):
    layers, terminal, p = tables[:3]
    result = []
    for i, m in enumerate(word):
        _, p, k = min((c + (terminal[f] if i+1 == len(layers) else 0), f, k)
                      for c, f, k in layers[i][p][m])
        result.append(k)
    return result


def physical_cost(name, rows, last, path):
    if name == "mobile":
        return total_cost(rows, last, path)
    cost, previous = 0, 0
    for row, option in zip(rows, path, strict=True):
        cost += price(row, previous, option)
        previous = CHANNEL[option[-1]]
    return cost + last * previous


def compare(name, graph, test, tables, old, baseline, words):
    layers, final, start, mask, options = tables
    h, policy = synthesize(tables)
    old_h, old_policy = baseline
    gap = witness(layers, final, start, len(layers[0][0]))
    words["stress"] = gap["masks"]
    routes, labels = {}, {}
    for key, word in words.items():
        best, indices = offline(layers, final, start, word)
        methods = dict(optimum=indices, greedy=greedy(tables, word),
                       reused=dispatch(old_policy, start, word, old_h))
        if policy:
            methods["compiled"] = dispatch(policy, start, word, h)
        if name == "axis":
            methods["fixed"] = [options.index(tuple(2 if m & (1 << j) else 0 for j in range(3)))
                                for m in word]
        else:
            methods["fixed"] = [options.index((4 if m & 2 else 1, 1, 4 if m & 1 else 1))
                                for m in word]
        labels[key] = {}
        for rule, ids in methods.items():
            path = tuple(options[k] for k in ids)
            assert tuple(map(mask, path)) == word
            # A reused route can lose its endpoint minimum on this new host.
            # Price every physical kernel, even when the new table omits it.
            rows, last = old
            cost = physical_cost(name, rows, last, path)
            if rule not in {"reused", "fixed"}:
                assert evaluate(layers, final, start, word, ids) == cost
            assert cost >= best
            if rule == "compiled":
                assert cost == best
            if key == "stress" and rule == "greedy":
                assert cost - best == gap["greedy_gap_ns"]
            index = routes.setdefault(path, len(routes))
            labels[key][rule] = dict(route=index, predicted_ns=cost)
    records = [dict(path=p, ns=[]) for p in routes]
    predictions = [torch.cat([graph.run(x, p) for x in test]) for p in routes]
    for policies in labels.values():
        reference = predictions[policies["optimum"]["route"]]
        for metric in policies.values():
            out = predictions[metric["route"]]
            assert torch.isfinite(out).all()
            metric["mse"] = float((reference-out).double().square().mean())
            metric["agreement"] = int((reference.argmax(1) == out.argmax(1)).sum())
    rng = random.Random(9846)
    for r in range(-4, 50):
        order = list(routes)
        rng.shuffle(order)
        x = test[r % len(test)]
        for path in order:
            start_ns = time.perf_counter_ns()
            graph.run(x, path)
            elapsed = time.perf_counter_ns() - start_ns
            if r >= 0:
                records[routes[path]]["ns"].append(elapsed)
    for item in records:
        item["median_ns"] = median(item["ns"])
    return dict(h=h, rows=old[0], final_ns=old[1], records=records,
                decisions=labels, words=words, greedy=gap)


@torch.inference_mode()
def main():
    torch.set_num_interop_threads(1)
    torch.backends.quantized.engine = "fbgemm"
    torch.manual_seed(802)
    dest = Path("out")
    dest.mkdir(exist_ok=True)
    for name in ("mobile", "axis"):
        torch.set_num_threads(1)
        previous = load_profile(name)
        archive, mask, options = previous[3:6]
        baseline = synthesize(previous)
        graph, calibration, test = inputs(name, archive)
        fixed = {str(b):tuple(map(mask, archive["records"][archive["names"][f"shared_{b}"]]["path"]))
                 for b in (0, 25, 50, 100)}
        for workers in (1, 2):
            torch.set_num_threads(workers)
            for rep in range(2):
                profile_rows = remeasure(name, graph, calibration, options)
                tables = transitions(name, *profile_rows)
                result = compare(name, graph, test, tables, profile_rows, baseline, fixed.copy())
                result.update(previous_sha256=previous[-1], workers=workers, repeat=rep)
                print(name, workers, rep, result["h"], result["greedy"]["greedy_gap_ns"], flush=True)
                (dest/f"{name}-{workers}-{rep}.json").write_text(json.dumps(result, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
