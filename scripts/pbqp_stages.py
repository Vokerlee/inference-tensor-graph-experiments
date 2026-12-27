"""Exchange activation bits within equal-resolution groups of a pretrained decoder."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from pbqp_anchor import TEST
from pbqp_decoder import CALIBRATION, Decoder, inputs, quantizer
from pbqp_stage_costs import GROUPS, plans


def errors(decoder, sites):
    handles = []
    try:
        for i, block in enumerate(decoder.blocks):
            for j, conv in enumerate(block.conv[::2]):
                assert conv.in_channels == conv.out_channels == 64
                hook = quantizer(4 if 3*i+j in sites else 8, j == 0)
                handles.append(conv.register_forward_pre_hook(hook))
        prediction = decoder.model.decoder(decoder.latent).clamp(0, 1)
        return (prediction - decoder.reference).flatten(1).double().square().mean(dim=1)
    finally:
        for handle in handles:
            handle.remove()


def direct_swaps(evaluate, sites):
    """One deterministic pass over equal-size exchanges within each group."""
    current = frozenset(sites)
    best = evaluate(current)
    for group in GROUPS:
        for i in group:
            if i not in current:
                continue
            for j in group:
                if j in current:
                    continue
                other = current.difference([i]).union([j])
                value = evaluate(other)
                if value < best:
                    current, best = other, value
                    break
    return sorted(current)


def pilot(model, block, root, record):
    calibration = Decoder(model, inputs(root, CALIBRATION), block)
    choices, gram, optimum = plans(record)
    cache = {}

    def evaluate(sites):
        key = frozenset(sites)
        if key not in cache:
            cache[key] = errors(calibration, key).mean().item()
        return cache[key]

    start = time.perf_counter()
    choices["swap"] = direct_swaps(evaluate, choices["site"])
    duration = time.perf_counter() - start
    calls = len(cache)
    held_out = Decoder(model, inputs(root, TEST), block)
    results = {}
    replay_drift = {}
    for label, sites in choices.items():
        assert [len(set(sites).intersection(g)) for g in GROUPS] == [3, 3, 3, 1]
        ids = [0] + [1+s for s in sites]
        prediction = float(gram[np.ix_(ids, ids)].sum())
        if label == "exact":
            assert abs(prediction - gram[0, 0] - optimum["float_cost"]) < 1e-14
        images = errors(held_out, set(sites))
        if label.startswith("block_"):
            previous = record["scores"][label[6:]]
            replay = held_out.error(previous["plan"], 4).square().mean(dim=1)
            torch.testing.assert_close(images, replay, atol=0, rtol=0)
            replay_drift[label] = float(np.max(np.abs(images.numpy() - previous["images"])))
        results[label] = dict(sites=sorted(sites), estimate=prediction,
                              calibration=evaluate(sites), images=images.tolist(),
                              mse=images.mean().item())
    return dict(scores=results, optimum=optimum, swap_seconds=duration, swap_calls=calls,
                max_abs_drift=replay_drift, cpu=next(
                    s.split(":", 1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                    if s.startswith("model name")))


@torch.inference_mode()
def main(root, out, source):
    sys.path.insert(0, str(root.resolve()))
    from taesd import TAESD, Block

    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    out.mkdir(exist_ok=True)
    for name in ("taesd", "taesdxl"):
        model = TAESD(str(root / f"{name}_encoder.pth"),
                      str(root / f"{name}_decoder.pth")).eval()
        record = json.loads((source / f"{name}.json").read_text())
        result = pilot(model, Block, root, record)
        (out / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
