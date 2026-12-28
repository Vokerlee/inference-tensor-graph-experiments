"""Use current block inputs to issue real precision requests during inference."""

from hashlib import sha256
import json
from pathlib import Path

import torch

from layout_advice_test import ROOT
from layout_alphabets import panel
from layout_immediate import audit_policy, compile_immediate
from layout_lookahead import load_profile, offline, transitions
from layout_replay import greedy, inputs, physical_cost, remeasure
from pbqp_axis_runtime import CHANNEL, TOKEN, convert
from pbqp_decoder import HELD_OUT


def statistic(x):
    return float(x.abs().max()/x.square().mean().sqrt())


def references(graph, image):
    x = graph.embed(image)
    result = []
    for block in graph.blocks:
        result.append(statistic(x))
        x = block.reference(x)
    return result


def decide(ratio):
    # Exercise nested legal requests. These thresholds have no accuracy guarantee.
    return 7 if ratio < 0.9 else 6 if ratio <= 1.1 else 2


def run(graph, image, model, tables, entries, scale):
    x, p = graph.embed(image), 0
    cases, word, route = [], [], []
    masks, kernels = tables[3:]
    for i, block in enumerate(graph.blocks):
        r = statistic(x)/scale[i]
        m = decide(r)
        f, k = entries[i][p, m]
        opt = kernels[k]
        assert masks(opt) == m and CHANNEL[opt[2]] == f
        x = block.run(convert(x, p, TOKEN[opt[0]]), opt)
        p = f
        cases.append(r)
        word.append(m)
        route.append(k)
    output = graph.classify(convert(x, p, 0))

    # Only after the last choice may the reference read the complete word.
    value, target = offline(*tables[:3], word)
    naive = greedy(tables, word)

    def cost(ids):
        return physical_cost("axis", model["rows"], model["final_ns"], [kernels[k] for k in ids])

    assert cost(route) == value <= cost(naive)
    reference = graph.run(image, [kernels[k] for k in target])
    assert torch.isfinite(reference).all() and torch.isfinite(output).all()
    if target == route:
        assert torch.equal(output, reference)
    digest = sha256()
    for y in (output, reference):
        digest.update(y.contiguous().numpy().tobytes())
    return dict(ratios=cases, word=word, emitted=route, offline=target,
                optimum_ns=value, greedy_ns=cost(naive),
                diff=float((output-reference).abs().max()), digest=digest.hexdigest())


@torch.inference_mode()
def main():
    torch.set_num_interop_threads(1)
    torch.set_num_threads(1)
    torch.backends.quantized.engine = "fbgemm"
    torch.manual_seed(802)
    graph, calibration, test = inputs("axis", load_profile("axis")[3])
    output = Path("out")
    output.mkdir(exist_ok=True)
    data = json.loads((ROOT/"synthesis.json").read_bytes())
    allowed = data["alphabet"]["common"]["plan"]
    structural = data["int8"]["common"]["plan"]
    scale = references(graph, calibration)
    cases = {name: raw for name, kind, raw in panel() if kind == "axis"}
    options = load_profile("axis")[5]
    for threads in (1, 2):
        torch.set_num_threads(threads)
        for rep in range(2):
            rows, last = remeasure("axis", graph, calibration, options)
            cases[f"new-axis-{threads}-{rep}"] = dict(rows=rows, final_ns=last)
    report = {}
    for name, profile in cases.items():
        torch.set_num_threads(int(name.split("-")[-2]))
        tables = transitions("axis", profile["rows"], profile["final_ns"])
        policy = compile_immediate(tables[:3], allowed)
        fallback = compile_immediate(tables[:3], structural)
        audit_policy(tables[:3], structural, fallback)
        row = dict(admissible=policy is not None)
        if name.startswith("new-"):
            row["prices"] = profile
        if policy is not None:
            audit_policy(tables[:3], allowed, policy)
            row["trials"] = {key: run(graph, x, profile, tables, policy, scale)
                             for key, x in zip(HELD_OUT.split(), test, strict=True)}
        elif not name.startswith("new-"):
            raise ValueError(name)
        report[name] = row
        print(name, row["admissible"], flush=True)
    raw = dict(scale=scale, records=report)
    (output/"replay.json").write_text(json.dumps(raw, separators=(",", ":"), allow_nan=False)+"\n")
    trials = [r for p in report.values() for r in p.get("trials", {}).values()]
    print("trials", len(trials), "unique plans", len({tuple(r["word"]) for r in trials}),
          "routes differ", sum(r["emitted"] != r["offline"] for r in trials),
          "outputs differ", sum(r["diff"] != 0 for r in trials),
          "beats greedy", sum(r["greedy_ns"] > r["optimum_ns"] for r in trials))


if __name__ == "__main__":
    main()
