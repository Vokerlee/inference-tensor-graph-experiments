"""Evaluate the effect of return formats on five pinned spatial filters."""

from hashlib import sha256
import json
from pathlib import Path
from struct import unpack
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np

from binary_winograd import A, B, CORNERS, M, W, decode, encode, parity_decode, parity_encode
from verify_winograd_return import direct, finite_checks, odd_inverse


REVISION = "462165984030d82259a11f4367a4eed129e94a7b"
URL = ("https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/resolve/"
       + REVISION + "/vae/diffusion_pytorch_model.safetensors")
NAMES = [f"decoder.up_blocks.3.resnets.{block}.conv{index}.weight"
         for block in range(3) for index in (1, 2) if block or index == 2]
CAPS = np.arange(1, 128, dtype=np.int64)
LIMIT = 32767


def read_range(start, length):
    """Refuse the body of any response other than the requested byte range."""
    if start < 0 or not 1 <= length <= 600000:
        raise ValueError("unapproved range size")
    span = f"bytes={start}-{start + length - 1}"
    request = Request(URL, headers={"Range": span, "Accept-Encoding": "identity"})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=40) as response:
                if response.status != 206 or not response.headers.get(
                    "Content-Range", ""
                ).startswith(span.replace("=", " ") + "/"):
                    raise ValueError("full or unrelated response")
                raw = response.read(length + 1)
                if len(raw) != length:
                    raise ValueError("unexpected byte count")
                return raw
        except (HTTPError, URLError, TimeoutError):
            if attempt == 2:
                raise
            sleep(2 * (attempt + 1))


def evaluate_row(weights):
    """Index all choices by the signed peak code of one output channel."""
    step = np.abs(weights).max() / CAPS
    assert step.min() > 0
    code = np.rint(weights[None, ...] / step[:, None, None, None]).astype(np.int64)
    taps = (W @ code @ W.T).transpose(0, 2, 3, 1)
    factor = np.maximum(1, np.gcd.reduce(np.abs(taps), axis=-1))
    reduced = taps // factor[..., None]
    valid = np.abs(reduced).max(axis=(1, 2, 3)) <= 127

    direct = np.minimum(127, LIMIT // np.abs(code).sum(axis=(1, 2, 3)))
    inside = np.where(valid, 31, 0)
    joint = np.minimum(inside, direct)
    plane_norm = np.abs(reduced).sum(axis=3).max(axis=(1, 2))
    independent = np.minimum(joint, LIMIT // (4 * plane_norm))
    corner_norm = np.abs(code[:, :, ::2, ::2]).sum(axis=1).max(axis=(1, 2))
    corner = np.minimum(joint, 16383 // np.maximum(1, 4 * corner_norm))
    decoded = code * step[:, None, None, None]
    error = np.abs(decoded - weights)
    tail = np.maximum(np.abs(decoded) - error, 0)
    denom = np.abs(weights).sum()
    base = error.sum(axis=(1, 2, 3)) / denom
    slope = tail.sum(axis=(1, 2, 3)) / (2 * denom)
    # Both axes use the original integer operator. A per-plane gcd is restored
    # before the inverse. The wide control removes the final word constraint.
    limits = dict(direct=direct, raw=independent, corner=corner,
                  parity=joint, odd=joint.copy(), wide=inside)
    return base, slope, limits


def extreme(weights, peak, cap):
    """Evaluate every rounding boundary from both sides with an independent loop."""
    scale = np.abs(weights).max() / peak
    decoded = np.rint(weights / scale) * scale
    largest = np.abs(weights - decoded)
    for k in range(cap):
        x = (k + 0.5) / cap
        for code in (k, k + 1):
            largest = np.maximum(largest, np.abs(weights * x - decoded * (code / cap)))
    return float(largest.sum() / np.abs(weights).sum())


def best_layer(weights, base, slope, limits):
    candidates = []
    for cap in CAPS:
        feasible = limits >= cap
        if not feasible.any(axis=1).all():
            break
        losses = np.where(feasible, base + slope / cap, np.inf)
        per_filter = losses.argmin(axis=1)
        errors = losses[np.arange(len(weights)), per_filter]
        candidates.append((float(errors.max()), int(cap), per_filter, errors))
    error, cap, selected, errors = min(candidates, key=lambda x: x[0])
    peaks = selected + 1
    for filt, g, expected in zip(weights, peaks, errors, strict=True):
        observed = extreme(filt, int(g), cap)
        assert abs(observed - expected) < 1e-12
    return dict(bound=error, activation=cap, weight_caps=peaks.tolist(),
                worst_filter=int(errors.argmax()), fixed7=int(limits[:, 6].min()))


def evaluate(layer):
    rows = [evaluate_row(f) for f in layer]
    base = np.stack([r[0] for r in rows])
    slope = np.stack([r[1] for r in rows])
    results = {}
    for key in rows[0][2]:
        limits = np.stack([r[2][key] for r in rows])
        results[key] = best_layer(layer, base, slope, limits)
    assert results["odd"] == results["parity"]
    for first, second in [("wide", "parity"), ("parity", "raw"),
                          ("parity", "corner"), ("direct", "parity")]:
        assert results[first]["bound"] <= results[second]["bound"] + 1e-13
    return results


def challenge(layer, cap):
    """Generate an input attaining the largest reduced F2 product at weight cap 7."""
    step = np.abs(layer).max(axis=(1, 2, 3), keepdims=True) / 7
    codes = np.rint(layer / step).astype(np.int64)
    kernel = W @ codes @ W.T
    gcd = np.maximum(1, np.gcd.reduce(np.abs(kernel), axis=1))
    reduced = kernel // gcd[:, None, :, :]
    norms = np.abs(reduced).sum(axis=1)
    channel, i, j = np.unravel_index(norms.argmax(), norms.shape)
    data = cap * np.sign(reduced[channel, :, i, j])[:, None, None] * np.outer(B[i], B[j])
    left = B @ data @ B.T
    terms = left * reduced[channel]
    narrow = terms.sum(axis=0)
    assert narrow[i, j] == 4 * cap * norms[channel, i, j]
    products = narrow * gcd[channel]
    reference = direct(data, codes[channel])
    assert np.abs(reference).max() < M // 2
    assert np.array_equal(reference, parity_decode(parity_encode(products)))
    assert np.array_equal(reference, odd_inverse(left, kernel[channel]))
    if all(abs(products[pos]) < M // 4 for pos in CORNERS):
        assert np.array_equal(reference, decode(encode(products)))
    wrapped = ((narrow + M // 2) % M - M // 2) * gcd[channel]
    naive = A @ wrapped @ A.T // 4
    return dict(filter=int(channel), axis=[int(i), int(j)], peak=int(narrow.max()),
                output=reference.tolist(), signed_prefix=naive.tolist(),
                mismatch=bool(np.any(naive != reference)))


def main():
    checks = finite_checks()
    print(checks, flush=True)
    size, = unpack("<Q", read_range(0, 8))
    header = read_range(8, size)
    manifest = json.loads(header)
    report = dict(revision=REVISION, header=sha256(header).hexdigest(),
                  finite=checks, layers={})
    for name in NAMES:
        entry = manifest[name]
        assert entry["shape"] == [128, 128, 3, 3] and entry["dtype"] == "F32"
        begin, end = entry["data_offsets"]
        assert end - begin == 589824
        raw = read_range(8 + size + begin, end - begin)
        values = np.frombuffer(raw, dtype="<f4").astype(np.float64).reshape(entry["shape"])
        assert np.isfinite(values).all()
        scores = evaluate(values)
        probe = challenge(values, scores["parity"]["fixed7"])
        report["layers"][name] = dict(sha256=sha256(raw).hexdigest(), returns=scores, probe=probe)
        print(name, {k: (v["activation"], v["fixed7"], round(v["bound"], 7))
                     for k, v in scores.items()}, flush=True)
    Path("winograd-carry.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
