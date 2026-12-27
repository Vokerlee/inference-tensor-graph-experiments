"""Evaluate the frozen one-third and two-thirds volume decisions on Kodak."""

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch

from pbqp_decoder import CALIBRATION, Decoder, inputs
from pbqp_stage_costs import GROUPS, exhaustive, fold, unpack
from pbqp_stages import errors

IMAGES = [f"kodim{i:02}.png" for i in range(1, 25)]


def candidates(anchor, frontier, count):
    budget = 127 * count
    g = np.asarray(anchor["gram"])
    weights = np.diag(g)[1:] + 2 * g[0, 1:]
    domains = [list(itertools.combinations(group, count*len(group)//3)) for group in GROUPS]
    _, assignment = exhaustive(*fold(g, domains))
    plans = {
        f"uniform{j}": [i for i in range(30) if (i % 3 == j) == (count == 1)]
        for j in range(3)
    }
    plans["block"] = [i for j in range(0, 30, 3)
                      for i in sorted(range(j, j+3), key=weights.__getitem__)[:count]]
    plans["stage"] = [i for group in GROUPS
                      for i in sorted(group, key=weights.__getitem__)[:count*len(group)//3]]
    plans["stage_exact"] = unpack(assignment, domains)
    for name in ("independent", "table", "descent"):
        plans[name] = frontier[name][str(budget)]["sites"]
    for sites in plans.values():
        assert sum(4**(i//9) for i in set(sites)) == budget
    return {name: tuple(sorted(sites)) for name, sites in plans.items()}


def evaluate(model, block, root, anchor, frontier):
    calibration = Decoder(model, inputs(root, CALIBRATION), block)
    choices = {k: candidates(anchor, frontier, k) for k in (1, 2)}
    distinct = sorted(set(p for group in choices.values() for p in group.values()))
    scores = {p: errors(calibration, set(p)).mean().item() for p in distinct}
    # Freeze all calibration choices before evaluating any test image.
    selections = {}
    for k, plans in choices.items():
        simple = ["uniform0", "uniform1", "uniform2", "block", "stage", "independent"]
        pool = simple + ["stage_exact", "table"]
        selections[k] = {key: min(group, key=lambda x: scores[plans[x]])
                         for key, group in (("simple", simple), ("augmented", pool))}
    by_plan = {p: [] for p in distinct}
    for start in range(0, len(IMAGES), 6):
        batch = inputs(root, " ".join(IMAGES[start:start+6]))
        held = Decoder(model, batch, block)
        for p in distinct:
            by_plan[p].extend(errors(held, set(p)).tolist())

    results = {}
    for k, plans in choices.items():
        record = {}
        for name, p in plans.items():
            values = np.asarray(by_plan[p])
            assert len(values) == 24 and np.isfinite(values).all()
            record[name] = dict(sites=p, calibration=scores[p], images=values.tolist(),
                                mean=float(values.mean()))
        pairs = {}
        for ref, target in (("block", "table"), ("stage", "table"), ("independent", "table"),
                            ("stage_exact", "table"), ("stage", "independent"),
                            ("uniform0", "table"), ("uniform1", "table"), ("uniform2", "table"),
                            ("simple", "augmented")):
            before = np.asarray(record[selections[k].get(ref, ref)]["images"])
            after = np.asarray(record[selections[k].get(target, target)]["images"])
            ix = np.random.default_rng(814).integers(0, 24, size=(5000, 24))
            delta = 1 - after[ix].sum(axis=1)/before[ix].sum(axis=1)
            pairs[f"{ref}->{target}"] = dict(
                reduction=float(1-after.mean()/before.mean()),
                interval=np.quantile(delta, [.025, .975]).tolist(),
                wins=int(sum(after < before)), losses=int(sum(after > before)),
                gain=float(np.maximum(before-after, 0).sum()),
                loss=float(np.maximum(after-before, 0).sum()))
        results[127*k] = dict(plans=record, selected=selections[k], comparisons=pairs)
    return dict(images=IMAGES, results=results)


@torch.inference_mode()
def main(root, out, statistics):
    sys.path.insert(0, str(root.resolve()))
    from taesd import TAESD, Block

    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    out.mkdir(exist_ok=True)
    for name in ("taesd", "taesdxl"):
        model = TAESD(str(root / f"{name}_encoder.pth"),
                      str(root / f"{name}_decoder.pth")).eval()
        anchor = statistics / "2026-12-27-pbqp-anchor" / f"{name}.json"
        frontier = statistics / "2026-12-27-pbqp-frontier" / f"{name}-frontier.json"
        report = evaluate(model, Block, root, json.loads(anchor.read_text()),
                          json.loads(frontier.read_text()))
        (out / f"{name}.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
