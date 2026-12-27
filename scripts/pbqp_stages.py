"""Exchange activation bits within equal-resolution groups of a pretrained decoder."""

from __future__ import annotations

import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from pbqp_anchor import TEST
from pbqp_decoder import CALIBRATION, Decoder, inputs, quantizer

GROUPS = (range(9), range(9, 18), range(18, 27), range(27, 30))
SCALE = 10**12


def domains():
    return [list(itertools.combinations(group, len(group) // 3)) for group in GROUPS]


def unpack(choices, options):
    return [i for group, a in zip(options, choices, strict=True) for i in group[a]]


def fold(gram, options):
    """Expand ||reference + sum of site perturbations||^2 by resolution."""
    vectors = []
    unary = []
    pairs = {}
    for i, group in enumerate(options):
        v = np.zeros((len(group), 31))
        for j, sites in enumerate(group):
            v[j, np.asarray(sites) + 1] = 1
        unary.append(((v @ gram) * v).sum(axis=1) + 2 * v @ gram[:, 0])
        for h, earlier in enumerate(vectors):
            pairs[h, i] = 2 * earlier @ gram @ v.T
        vectors.append(v)
    return unary, pairs


def nearest(t):
    return np.rint(SCALE * t).astype(np.int64)


def exhaustive(u, w):
    """Use one 84-by-84 slab at a time, enumerate every feasible plan."""
    best = None
    for d, a in itertools.product(range(len(u[3])), range(len(u[0]))):
        b = u[1] + w[0, 1][a] + w[1, 3][:, d]
        c = u[2] + w[0, 2][a] + w[2, 3][:, d]
        slab = b[:, None] + c[None, :] + w[1, 2] + (u[3][d] + u[0][a] + w[0, 3][a, d])
        i, j = np.unravel_index(slab.argmin(), slab.shape)
        item = slab[i, j].item(), (a, int(i), int(j), d)
        if best is None or item < best:
            best = item
    return best


def descent(u, w):
    plan = [int(x.argmin()) for x in u]
    while True:
        old = plan.copy()
        for i, term in enumerate(u):
            scores = term.copy()
            for j, p in enumerate(plan):
                if i < j:
                    scores += w[i, j][:, p]
                if j < i:
                    scores += w[j, i][p]
            if scores.min() < scores[plan[i]]:
                plan[i] = int(scores.argmin())
        if plan == old:
            return plan


def plans(record):
    gram = np.asarray(record["gram"])
    assert gram.shape == (31, 31) and np.allclose(gram, gram.T, atol=1e-15, rtol=0)
    options = domains()
    u, w = fold(gram, options)
    real, x = exhaustive(u, w)
    integer, ix = exhaustive(list(map(nearest, u)), {k: nearest(t) for k, t in w.items()})
    assert x == ix and abs(integer/SCALE - real) <= 5.01 / SCALE
    diagonal = np.diag(gram)[1:] + 2 * gram[0, 1:]
    chosen = {
        "site": [a for g in GROUPS for a in sorted(g, key=diagonal.__getitem__)[:len(g)//3]],
        "group": unpack([v.argmin() for v in u], options),
        "descent": unpack(descent(u, w), options),
        "exact": unpack(x, options),
    }
    for key in ("independent", "joint", "direct"):
        chosen["block_" + key] = [3*i+j for i, j in enumerate(record["scores"][key]["plan"])]
    return chosen, gram, dict(choices=x, cost=integer, scale=SCALE, float_cost=real)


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
