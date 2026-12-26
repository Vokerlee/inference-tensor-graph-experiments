"""Check a scale prediction using one early and one late K256 product."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import PIL

from mobile_scale_input import IMAGE_BLOB, MODEL_DIGEST, logits, parameters, prefix


LABELS = np.repeat(np.arange(4), 64)


def bf16(x):
    words = x.astype("<f4").view("<u4")
    high = (words + 0x7fff + ((words >> 16) & 1)) >> 16
    return (high << 16).view("<f4").astype(np.float64)


def encode(x):
    """Signed labels 0, +/-1 through +/-14. Coarser ties use one bit."""
    magnitude = np.abs(x)
    n = np.rint(magnitude).astype(np.int32)
    assert np.max(n) <= 7
    half = np.maximum(1, n & -n)
    at_tie = ((n // half) % 4) == 3
    up = (magnitude > n) | ((magnitude == n) & at_tie)
    return (np.sign(x) * np.where(n, 2 * n - 1 + up, 0)).astype(np.int32)


def digits(labels, distances):
    """Decode via interval representatives with integer tie handling."""
    a = np.abs(labels)
    quarter = np.where(a, 4 * ((a + 1) // 2) + 1 - 2 * (a % 2), 0)
    divisor = 4 << np.minimum(distances, 4)
    whole, remainder = np.divmod(quarter, divisor)
    inc = (2 * remainder > divisor) | ((2 * remainder == divisor) & (whole % 2 == 1))
    return (np.sign(labels) * (whole + inc)).astype(np.int32)


def check_table():
    positive = (np.arange(0x40e1, dtype="<u4") << 16).view("<f4").astype(np.float64)
    assert positive[-1] == 7
    x = np.concatenate((-positive, positive))
    labels = encode(x)
    responses = []
    for distance in range(5):
        d = digits(labels, distance)
        assert np.array_equal(d, np.rint(x / (2 ** distance)))
        responses.append(d)
    table = np.unique(np.stack(responses, axis=1), axis=0)
    sizes = [int(np.unique(col, return_counts=True)[1].max()) for col in table.T]
    assert len(table) == len(np.unique(labels)) == 29 and sizes == [2, 4, 8, 15, 29]
    return dict(words=len(x), distances=5, profiles=len(table), largest_fibers=sizes)


def rank_mod(w, p=65537):
    """Exhibit independent output columns. All products fit in int64."""
    a = w.astype(np.int64) % p
    pivots = []
    for col in range(a.shape[1]):
        start = len(pivots)
        rows = np.flatnonzero(a[start:, col])
        if not len(rows):
            continue
        row = rows[0] + start
        a[[start, row]] = a[[row, start]]
        v = (a[start, col:] * pow(int(a[start, col]), -1, p)) % p
        rest = a[start + 1:, col:]
        rest[:] = (rest - rest[:, :1] * v) % p
        pivots.append(col)
        if len(pivots) == len(w):
            break
    return len(pivots), pivots[-1] if pivots else None


def speculate(x, w):
    peak = np.maximum.accumulate(np.max(np.abs(x), axis=1))
    steps = np.exp2(np.ceil(np.log2(peak / 7))).astype(np.float64)
    assert np.all(steps * 7 >= peak) and np.all(steps * 3.5 < peak)
    profiles = encode(x[:-1] / steps[:-1, None])
    predicted = digits(profiles[:, :256], LABELS)
    early = predicted @ w[:256]
    result = np.zeros((49, 1280), dtype=np.int32)
    wrong = np.zeros_like(result)
    shifts = np.log2(steps[-1] / steps[:-1]).astype(int)
    for i, t in enumerate(shifts):
        if t >= 4:
            continue
        desired = digits(profiles[i], t)
        keep = np.concatenate((LABELS != t, np.ones(64, dtype=bool)))
        delta = desired - np.pad(predicted[i], (0, 64))
        assert np.count_nonzero(keep) == 256 and not np.any(delta[~keep])
        assert np.abs(delta).max() <= 7
        result[i] = early[i] + delta[keep] @ w[keep]
        wrong[i] = early[i] + desired[keep] @ w[keep]
    last = np.rint(x[-1] / steps[-1]).astype(np.int32)
    result[-1] = wrong[-1] = last[:256] @ w[:256] + last[256:] @ w[256:]
    step = steps[-1].item()
    ref = np.rint(x / step).astype(np.int64) @ w.astype(np.int64)
    assert np.array_equal(result, ref)
    assert np.any(wrong != ref)
    values, counts = np.unique(shifts, return_counts=True)
    trace = dict(prefix_peak=peak[0].item(), peak=peak[-1].item(), step=step,
                 shift_counts=dict(zip(map(str, values), counts.tolist())),
                 prefix_exponents=np.log2(steps).astype(int).tolist(),
                 entries=ref.size, mismatches=int(np.sum(ref != result)),
                 negative_control_changes=int(np.sum(ref != wrong)),
                 reference_sha256=sha256(ref.astype("<i4").tobytes()).hexdigest())
    return step, ref, result, trace


def main():
    report = dict(checkpoint=MODEL_DIGEST, image=IMAGE_BLOB, numpy=np.__version__,
                  pillow=PIL.__version__, table=check_table())
    fields = parameters()
    x = bf16(prefix(fields))
    weights = fields["conv_head.weight"][:, :, 0, 0].T
    assert weights.shape == (320, 1280)
    scale = np.max(np.abs(weights), axis=0) / 127
    assert np.all(scale > 0)
    w = np.rint(weights / scale).astype(np.int32)
    report["panel_missing_rows"] = [
        int(np.sum(np.all(panel == 0, axis=1))) for panel in np.split(w, 10, axis=1)
    ]
    report["rank_mod_65537"], report["last_pivot"] = rank_mod(w)
    report["input_sha256"] = sha256(x.astype("<f4").tobytes()).hexdigest()
    step, ref, candidate, report["projection"] = speculate(x, w)
    expected = logits(fields, ref * step * scale)
    actual = logits(fields, candidate * step * scale)
    assert np.array_equal(expected, actual)
    unquantized = logits(fields, x @ weights)
    report["logits"] = dict(entries=actual.size, mismatch=int(np.sum(expected != actual)),
                            top1=int(actual.argmax()), bf16_input_fp_weights_top1=int(unquantized.argmax()),
                            relative_l2_to_fp=float(np.linalg.norm(expected - unquantized)
                                                    / np.linalg.norm(unquantized)))
    Path("mobile.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
