"""Compare a single paid query with continuation and simple controls.

Re-use the 5,000 inputs of the deployment experiment for paired analysis.
The fee-only control observes block 7 when eligible but cannot act on it.
All models retain the same 1,000 classifier outputs.
"""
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
from layout_feedback_inference import statistic
from layout_guard_images import TARGETS, validate_targets
from layout_lookahead import evaluate, offline
from layout_onboard import immediate
from layout_protect import study
from layout_tail import compile_tail
from layout_tail_check import cohort
from layout_veto import replay
from pbqp_axis_runtime import AxisGraph, CHANNEL, OPTIONS, SHA, TOKEN, convert
from pbqp_kernel_runtime import profile


OUT = Path("out")


def assemble():
    games = list(cohort().values())
    game, plan, bundle = study(2)
    assert game == games[-1]
    report, once = compile_tail(games, plan, 7, 1, [12])
    assert report["changed"] == 1024
    return game, dict(fixed=bundle["fixed"], probe=once[-1], once=once[-1],
                      continued=bundle["feedback_protected"],
                      greedy7=immediate(game, 7), greedy6=immediate(game, 6))


def launch(graph, image, blob, levels, observe_only=False, charges=None):
    x = graph.embed(image)
    state = p = votes = tests = 0
    for i, block in enumerate(graph.blocks):
        slot = 6*state
        if blob[slot+3]:
            tests |= 1 << i
            if charges is not None and i == 6:
                charges.append(profile(lambda: statistic(x) <= levels[i]))
            decision = statistic(x) <= levels[i]
            if decision and not (observe_only and i == 6):
                votes |= 1 << i
                slot += 3
        k, state = blob[slot+1], blob[slot+2]
        opt = OPTIONS[k]
        x = block.run(convert(x, p, TOKEN[opt[0]]), opt)
        p = CHANNEL[opt[2]]
    return graph.classify(convert(x, p, 0)), votes, tests


@torch.inference_mode()
def main():
    validate_targets()
    OUT.mkdir(exist_ok=True)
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
    train, test = reserved(images)
    data = json.loads((ROOT/"labeled"/"training.json").read_bytes())
    assert data["classes"] == TARGETS and data["sha256"] == SHA
    assert [entry[1:] for entry in data["calibration"]] == [list(t[1:]) for t in train]
    held = ROOT/"labeled"/"policies"/"protected"/"heldout.json"
    assert [list(t) for t in test] == json.loads(held.read_bytes())
    levels = [sorted(col)[74] for col in zip(*data["statistics"], strict=True)]
    game, blobs = assemble()
    fp_route = offline(*game, [0]*12)[1]
    fp_path = [OPTIONS[k] for k in fp_route]

    def execute(key, image):
        if key == "fp32":
            return graph.run(image, fp_path), 0, 0
        return launch(graph, image, blobs[key], levels, key == "probe")

    charges = []
    for i, _, _ in train:
        launch(graph, images[i][0].unsqueeze(0), blobs["once"], levels, charges=charges)
    meta = dict(threads=2, probes_ns=charges, programs={k: v.hex() for k, v in blobs.items()})
    (OUT/"controls.json").write_text(json.dumps(meta, indent=2)+"\n")
    print("isolated comparisons ns", len(charges), median(charges), flush=True)
    methods = list(blobs)+["fp32"]
    for i, _, _ in train[:6]:
        image = images[i][0].unsqueeze(0)
        for key in methods:
            execute(key, image)
    rng = random.Random(9711)
    summary = {k: [] for k in methods}
    with gzip.GzipFile(OUT/"queries.jsonl.gz", "wb", mtime=0) as stream:
        for index, (i, label, name) in enumerate(test):
            image = images[i][0].unsqueeze(0)
            rng.shuffle(methods)
            timed, rows = {}, {}
            for key in methods:
                start = perf_counter_ns()
                result = execute(key, image)
                timed[key] = (*result, perf_counter_ns()-start)
            assert torch.equal(timed["fixed"][0], timed["probe"][0])
            assert timed["once"][1] & 64 == timed["continued"][1] & 64
            for key, (scores, votes, tests, ns) in timed.items():
                assert torch.isfinite(scores).all()
                if key == "fp32":
                    masks, route = [0]*12, fp_route
                else:
                    masks, route = replay(blobs[key], votes)
                best = offline(*game, masks)[0]
                value = evaluate(*game, masks, route)
                assert value >= best and (key.startswith("greedy") or best == value)
                top = int(scores.argmax())
                rows[key] = [votes, tests, top, value, best, ns]
                summary[key].append((top == label, value > best, ns))
            assert rows["once"][3] <= rows["fixed"][3]
            assert rows["continued"][3] <= rows["fixed"][3]
            stream.write((json.dumps([name, label, rows], separators=(",", ":"))+"\n").encode())
            if index % 500 == 0:
                print("image", index, flush=True)
    for k, records in summary.items():
        correct, above, ns = zip(*records)
        print(k, sum(correct), sum(above), median(ns), flush=True)


if __name__ == "__main__":
    main()
