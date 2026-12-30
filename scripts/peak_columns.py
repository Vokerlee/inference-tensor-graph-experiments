"""Check last-peak distinctions at a final byte for trained convolution weights."""

from hashlib import sha256
from itertools import combinations
import json
from math import perm
from pathlib import Path

import numpy as np

from verify_dense_operands import MODEL, REVISION, TRANSFER, URL, coded_layers

SOURCE = Path("reports/statistics/2026-12-27-dense-operands/dense-operands.json")
CHANNELS = 128
N = CHANNELS * 9
K = CHANNELS * 7
D = 1536
Q = 7


def grid(x):
    """Use units of 1/512. All arguments here have exact integer coordinates."""
    y = np.asarray(x, dtype=np.float64) * 512
    assert np.all(y == np.rint(y))
    return y.astype(np.int64)


def nearest(numerator, denominator):
    whole, remainder = np.divmod(numerator, denominator)
    up = (2 * remainder > denominator) | (
        (2 * remainder == denominator) & (whole % 2 == 1)
    )
    return whole + up.astype(np.int64)


def peaks():
    levels = np.concatenate(
        [(1 + np.arange(512) / 512) * (2**exponent) for exponent in range(3)]
    )
    assert np.array_equal(levels.astype(np.float16), levels)
    boundary = levels * 14
    rounded = boundary.astype(np.float16)
    peaks = np.where(
        rounded < boundary, rounded, np.nextafter(rounded, np.float16(0))
    )
    x, p = grid(levels), grid(peaks)
    assert len(set(p)) == D and p.min() > x.max()
    assert np.all(np.diff(x) > 0) and np.all(np.diff(p) > 0)
    assert np.all(nearest(Q * x, p) == 1)
    assert np.all(nearest(Q * x[:-1], p[1:]) == 0)
    for code in range(Q + 1):
        values = (peaks.astype(np.float64) * code / Q).astype(np.float16)
        # Another common grid for the smaller correction values.
        units = values.astype(np.float64) * 4096
        assert np.all(units == np.rint(units))
        assert np.all(nearest(Q * units.astype(np.int64), p * 8) == code)
        assert np.all(values <= peaks)
    return dict(levels=D, lowest_peak=float(peaks.min()), highest_peak=float(peaks.max()),
                peak_grid_sha256=sha256(p.astype("<i8").tobytes()).hexdigest())


def labels(prefix):
    nonzero = np.any(prefix, axis=0)
    # First nonzero component positive. Keep a direct count of zero vectors.
    width = prefix.shape[1]
    if not prefix.shape[0]:
        return width, 0
    first = prefix[np.argmax(prefix != 0, axis=0), np.arange(width)]
    oriented = (prefix * np.sign(first)).T.astype("i1")
    return int((~nonzero).sum()), len(set(map(bytes, oriented[nonzero])))


def audit(matrix, pair):
    selected = np.zeros(9, dtype=bool)
    selected[list(pair)] = True
    late = np.abs(matrix[:, selected].reshape(CHANNELS, -1))
    prefix = matrix[:, ~selected].reshape(CHANNELS, K)
    v = np.sum(prefix**2, axis=1)
    u = late.sum(axis=1) - 28
    units = np.sum(late == 1, axis=1)
    rows = (units >= 2) & (v > 0) & (u > 0) & (u**2 >= 13 * v)
    zero, unique = labels(prefix[rows])
    return dict(last=10 * pair[0] + pair[1], rows=int(rows.sum()), zero=zero,
                distinct=unique, passed=zero == 0 and unique == K)


def run():
    assert labels(np.array([[0, -1, 1, 0], [0, 0, 0, 1]])) == (1, 2)
    assert 2 * CHANNELS * np.exp(-13 / 2) <= 0.5
    for bias in range(-128, 128):
        boundary = 64 - bias
        assert abs(boundary) <= 28 * Q
        assert round((boundary + bias) / 128) == 0
        assert round((boundary + 1 + bias) / 128) == 1
    lower_bits = K - 1 + (perm(D, K) - 1).bit_length()
    assert lower_bits > 8 * N
    assert Q * Q * N < 2**16
    control_bits = 17 * CHANNELS + 16
    result = dict(peaks=peaks(), inputs=N, prefix=K, bits_if_certified=lower_bits,
                  bytes_to_bits=8 * N, bits_with_prior_peak=control_bits, banks=[])
    ref = json.loads(SOURCE.read_text())
    transfer = f"https://huggingface.co/{MODEL}/resolve/{TRANSFER}/vae/diffusion_pytorch_model.safetensors"
    for cohort, url, revision in (("development", URL, REVISION), ("transfer", transfer, TRANSFER)):
        frozen = ref[cohort]
        assert frozen["revision"] == revision
        for name, _, _, codes, _ in coded_layers(url, frozen):
            digest = sha256(codes.astype("i1").tobytes()).hexdigest()
            assert digest == frozen["layers"][name]["codes"]
            matrix = codes.reshape(CHANNELS, CHANNELS, 9).transpose(0, 2, 1)
            rows = [audit(matrix, pair) for pair in combinations(range(9), 2)]
            bad = [row for row in rows if not row["passed"]]
            result["banks"].append(
                dict(cohort=cohort, name=name, codes=digest, failures=bad,
                     passed=len(rows) - len(bad), retained_rows=[r["rows"] for r in rows])
            )
            print(cohort, name, len(bad), min(r["rows"] for r in rows), flush=True)
    assert len(result["banks"]) == 10
    result["passed"] = sum(b["passed"] for b in result["banks"])
    Path("peak-columns.json").write_text(json.dumps(result, indent=4) + "\n")
    print(result["passed"], "of 360 passed")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable integer and digest checks")
    run()
