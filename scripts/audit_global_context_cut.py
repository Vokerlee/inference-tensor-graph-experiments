"""Re-evaluate the crossed inputs via four token counts, without interval identities."""

import argparse
import json
from decimal import Decimal as D, ROUND_HALF_EVEN, localcontext
from hashlib import sha256
from pathlib import Path

from global_context_source import load


def decimal(x):
    return D(x.numerator) / D(x.denominator)


def bf16(x):
    """Quantize using a binary binade found by ordered comparisons."""
    a = abs(x)
    lo, hi = -126, 128
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if a >= D(2)**mid:
            lo = mid
        else:
            hi = mid
    unit = D(2)**(lo - 7)
    return (x / unit).to_integral_value(rounding=ROUND_HALF_EVEN) * unit


def response_map(source):
    def vector(key):
        return list(map(decimal, source[key]))

    def matrix(key):
        return [list(map(decimal, row)) for row in source[key]]

    def dot(u, v):
        return sum(a * b for a, b in zip(u, v, strict=True))

    def layer(name):
        weights, bias = matrix(name + ".weight"), vector(name + ".bias")
        return lambda x: [dot(row, x) + b for row, b in zip(weights, bias, strict=True)]

    score = matrix("conv_attn.weight")[0]
    half = D("0.5")
    direction = [(-1)**i * half for i in range(32)] + [
        half if w >= 0 else -half for w in score[32:]]
    types = [[1 + sign * direction[i] for i, sign in enumerate([s] * 32 + [t] * 32)]
             for s, t in ((1, 1), (-1, -1), (1, -1), (-1, 1))]
    weights = [(dot(score, row) + decimal(source["conv_attn.bias"][0])).exp()
               for row in types]
    reduce = layer("mlp_add.fc1")
    expand = layer("mlp_add.fc2")
    gains = vector("mlp_add.norm.weight")
    offsets = vector("mlp_add.norm.bias")

    def outputs(h):
        counts = [(4096 - h) // 2] * 2 + [h // 2] * 2
        masses = [k * w for k, w in zip(counts, weights)]
        pooled = [dot(masses, col) / sum(masses) for col in zip(*types)]
        hidden = reduce(pooled)
        mu = sum(hidden) / len(hidden)
        stdev = (sum((x - mu)**2 for x in hidden) / len(hidden) + D("0.000001")).sqrt()
        gates = [max(D(0), (x - mu) / stdev * g + o)
                 for x, g, o in zip(hidden, gains, offsets, strict=True)]
        return [bf16(1 + s * dx + y) for dx, y in zip(direction, expand(gates))
                for s in (-1, 1)]

    return outputs


def verify(p, certificate):
    outputs = response_map(p)
    anchor = outputs(0)
    digest = sha256()
    counts = []
    for h in range(512, 4097, 2):
        changed = bytes(x != y for x, y in zip(outputs(h), anchor, strict=True))
        digest.update(changed)
        counts.append(sum(changed))
    expected = certificate["finite"]
    assert digest.hexdigest() == expected["changed_mask_sha256"]
    assert min(counts) == expected["minimum_changed"]
    return {"decimal_digits": 60, "comparisons": len(counts) * len(anchor),
            "changed_mask_sha256": digest.hexdigest()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--certificate", type=Path, required=True)
    parser.add_argument("--local", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    p, receipt = load(args.local)
    certificate = json.loads(args.certificate.read_text())
    assert receipt == certificate["source"]
    with localcontext() as ctx:
        ctx.prec = 60
        report = verify(p, certificate)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(report)
