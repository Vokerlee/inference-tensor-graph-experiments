"""Check a scale-dependent tiling prediction against a trained consumer."""

from collections import Counter
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np
import torch

from tinyvit_delivery import digest, errors, prepare
from tinyvit_return import BLOBS, load_network, sample_batch
from value_delivery import HEADS, INPUTS, OPERATOR, RESULT, ROWS


PREVIOUS = Path(__file__).resolve().parents[1] / "reports/statistics/2026-12-30-value-delivery"
WIDTH = INPUTS // 4
TOKENS = 49
PRIME = 65521
PAIRINGS = ("01-23", "02-13", "03-12")


def determinant(matrix):
    """Integer elimination in a prime field. A nonzero residue proves full rank."""
    work = np.asarray(matrix, dtype=np.int64) % PRIME
    assert work.shape == (INPUTS, INPUTS)
    result = 1
    for i in range(INPUTS):
        candidates = np.flatnonzero(work[i:, i])
        if not len(candidates):
            return 0
        j = i + candidates[0]
        if i != j:
            work[[i, j]] = work[[j, i]]
            result = -result
        pivot = int(work[i, i])
        result = result * pivot % PRIME
        factors = work[i + 1:, i:i + 1] * pow(pivot, -1, PRIME) % PRIME
        work[i + 1:, i:] -= factors * work[i, i:]
        work[i + 1:, i:] %= PRIME
    return result


def two_bytes(q, a, b, d):
    """Find u,v with a*u + 3*b*v = 2*d*q using a parity adjustment."""
    stride = torch.where((a == 2) & (b == 1), 2, 1)
    target = 2 * d * q
    limit = 127 // stride
    v = stride * (target.double() / (3 * b * stride)).round().long().clamp(-limit, limit)
    u = (target - 3 * b * v) // a
    assert torch.equal(target, a * u + 3 * b * v)
    assert max(u.abs().max(), v.abs().max()) <= 127
    return u, v


def scalar_check():
    gains = torch.tensor(list(product((1, 2), repeat=4))).unsqueeze(-1)
    a, b, _, d = gains.unbind(1)
    q = torch.arange(-127, 128)
    u, v = two_bytes(q, a, b, d)
    return {"cases": u.numel(), "peak_u": int(u.abs().max()), "peak_v": int(v.abs().max())}


def shifted(groups, weights):
    """Return exact integer products, scale masks and decoded activations."""
    peaks = groups.abs().amax(dim=-1, keepdim=True)
    maximum = peaks.amax(dim=-2, keepdim=True)
    assert maximum.min() > 0
    gains = 1 + (2 * peaks > maximum).long()
    step = maximum.double() / 254
    codes = (groups.double() / (step * gains)).round().long()
    assert codes.abs().max() <= 127
    a, b, c, d = gains.unbind(-2)
    x, y, z, q = codes.unbind(-2)
    u, v = two_bytes(q, a, b, d)
    wa, wb, wc, wd = weights.long().split(WIDTH, dim=1)
    left = torch.cat((x, u), -1) @ torch.cat((2 * wa, wd), 1).T
    right = torch.cat((y, v), -1) @ torch.cat((2 * wb, 3 * wd), 1).T
    last = z @ wc.T
    twice = a * left + b * right + 2 * c * last
    split = a * (x @ wa.T) + b * (y @ wb.T) + c * last + d * (q @ wd.T)
    direct = (codes * gains).flatten(-2) @ weights.long().T
    assert torch.equal(twice, 2 * direct) and torch.equal(split, direct)
    masks = ((gains.squeeze(-1) - 1) * torch.tensor([1, 2, 4, 8])).sum(-1)
    return (codes * gains * step).flatten(-2), masks, digest(direct)


def derived_inputs(x, weights):
    groups = x.unflatten(-1, (4, WIDTH))
    shifted_input, masks, checksum = shifted(groups, weights)
    variants = {"reference": x.double(), "shift": shifted_input}
    for key in ("global", *PAIRINGS, "separate"):
        decoded = torch.empty_like(groups, dtype=torch.float64)
        partitions = {"global": "0123", "separate": "0-1-2-3"}.get(key, key)
        for part in partitions.split("-"):
            idx = [int(i) for i in part]
            values = groups[..., idx, :].double()
            step = values.abs().amax(dim=(-1, -2), keepdim=True) / 127
            assert step.min() > 0
            decoded[..., idx, :] = (values / step).round().clamp(-127, 127) * step
        variants[key] = decoded.flatten(-2)
    return variants, masks.tolist(), checksum


def witnesses(masks):
    def pairs(row):
        return [(i, j) for i, j in combinations(sorted(set(row)), 2) if (i ^ j).bit_count() == 1]

    all_masks = [v for row in masks for v in row]
    return {
        "histogram": dict(sorted(Counter(all_masks).items())),
        "pairs": pairs(all_masks),
        "by_window": [pairs(row) for row in masks],
        "masks": masks,
    }


def probe(model, batch, attention, expected, stored):
    values, projection, scale, offset, packed = prepare(attention)
    assert packed == stored
    weights = torch.from_numpy(values.reshape(INPUTS, INPUTS))
    output_weight = torch.from_numpy(projection.transpose(1, 0, 2).reshape(INPUTS, INPUTS))
    captured = {}

    def capture(module, inputs, output):
        (hidden,) = inputs
        x = module.norm(hidden)
        assert x.shape == (len(BLOBS), TOKENS, INPUTS)
        qkv = module.qkv(x).reshape(len(BLOBS), TOKENS, HEADS, 3, ROWS)
        query, key, _ = (part.transpose(1, 2) for part in qkv.unbind(3))
        scores = query * module.scale @ key.transpose(-2, -1)
        probs = (scores + module.get_attention_biases(hidden.device)).softmax(dim=-1)
        assert digest(probs) == expected["attention_sha256"], digest(probs)
        captured.update(probs=probs, x=x, original=output.clone())

    handle = attention.register_forward_hook(capture)
    try:
        original = model(batch)
    finally:
        handle.remove()

    variants, masks, direct_hash = derived_inputs(captured["x"], weights)
    reference = {}
    records = {}
    for key, decoded in variants.items():
        raw = decoded @ weights.double().T
        heads = raw.reshape(len(BLOBS), TOKENS, HEADS, ROWS).transpose(1, 2)
        mixed = (captured["probs"].double() @ heads).transpose(1, 2).reshape_as(decoded)
        out = (mixed @ output_weight.double().T * scale.double() + offset.double()).float()

        def inject(module, inputs, output):
            return out.clone()

        handle = attention.register_forward_hook(inject)
        try:
            logits = model(batch)
        finally:
            handle.remove()
        if key == "reference":
            reference.update(value=raw, out=out, logits=logits)
        records[key] = {
            "input": errors(decoded, variants["reference"]),
            "value": errors(raw, reference["value"]),
            "projected": errors(out, reference["out"]),
            "logits": errors(logits, reference["logits"]),
            "vs_original_projected": errors(out, captured["original"]),
            "vs_original_logits": errors(logits, original),
            "top1": logits.argmax(-1).tolist(),
            "logits_sha256": digest(logits),
        }
    return {
        "determinant": determinant(values.reshape(INPUTS, INPUTS)),
        "conditions": witnesses(masks),
        "traces": records,
        "shifted_product_sha256": direct_hash,
        "attention_sha256": digest(captured["probs"]),
        "original_logits_sha256": digest(original),
        "original_top1": original.argmax(-1).tolist(),
    }


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    expected = json.loads((PREVIOUS / RESULT).read_text())
    weights = (PREVIOUS / OPERATOR).read_bytes()
    assert len(weights) == 4 * INPUTS**2
    checks = scalar_check()
    root = Path("tinyvit-inputs")
    root.mkdir(exist_ok=True)
    model = load_network(root)
    batch = sample_batch(model, root)
    blocks = model.stages[3].blocks
    assert len(blocks) == 2
    for block in blocks:
        block.attn.fused_attn = False
    print(torch.backends.cpu.get_cpu_capability(), flush=True)
    original = model(batch)
    if digest(original) != expected["original_logits_sha256"]:
        print("Unchanged logits differ from the frozen reference:", digest(original), flush=True)
        raise SystemExit(42)
    results = []
    size = 2 * INPUTS**2
    for i, block in enumerate(blocks):
        record = probe(
            model, batch, block.attn, expected["observations"][i], weights[i * size:(i + 1) * size]
        )
        assert record["original_logits_sha256"] == expected["original_logits_sha256"]
        results.append(record)
    result = {"prime": PRIME, "scalar_check": checks, "probes": BLOBS, "blocks": results}
    Path("scale-tiling.json").write_text(json.dumps(result, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
