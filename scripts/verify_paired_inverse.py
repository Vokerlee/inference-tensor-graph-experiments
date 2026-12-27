"""Audit pair-local binary returns on the fixed spatial cohort."""

from hashlib import sha256
import json
from pathlib import Path
from struct import unpack

import numpy as np

from binary_winograd import B, M, W
from paired_inverse import interior, ordinary_eleven, row_limits, spatial, witness
from trained_spatial_precision import NAMES, REVISION, read_range
from verify_winograd_return import direct, odd_inverse


def complete_domain():
    """Enumerate all pairs of parity vectors at b=2 including every lift."""
    order = 4
    h = np.array([[1, 1], [1, -1]])
    missing = 0
    total = 0
    for r0, r1, k0, k1 in np.ndindex(8, 8, 4, 4):
        r = np.array([r0, r1])
        s = 2 * np.array([k0, k1]) + (r & 1)
        reference = np.stack((r + s, r - s)) // 2 % order
        rows = np.stack((r, s)) @ h
        assert np.array_equal(interior(rows, modulus=order), reference)
        missing += int(not np.array_equal(interior(rows, True, order), reference))
        total += 1
    assert missing > 0
    return dict(order=order, pairs=total, signed_without_guard_fails=missing)


def check_filter(kernel, peak):
    limits = row_limits(kernel, peak)
    row = int(np.argmin(limits))
    safe = limits < M // 2
    probes = 0
    for j in (0, 1):
        data = witness(kernel, peak, j + 1)
        left = B @ data @ B.T
        right = W @ kernel @ W.T
        p = (left * right).sum(axis=0)
        assert p[j + 1, 1:3].sum() // 2 == limits[j]
        answer = direct(data, kernel)
        assert np.abs(answer).max() < M // 2
        assert np.array_equal(answer, ordinary_eleven(data, kernel))
        assert np.array_equal(answer, odd_inverse(left, right))
        assert np.array_equal(answer, spatial(p))
        if safe.any():
            assert np.array_equal(answer, spatial(p, row == 0))
        probes += int(not np.array_equal(answer, spatial(p, j == 0)))
    return limits, probes


def axis_screen(filters, peak):
    rows = [check_filter(kernel, peak) for kernel in filters]
    limits = np.stack([r[0] for r in rows])
    safe = limits < M // 2
    norms = limits // peak
    return {
        "worst_by_row": limits.max(axis=0).tolist(),
        "worst_if_selectable": int(limits.min(axis=1).max()),
        "common_row_safe": bool(safe.all(axis=0).any()),
        "best_common_peak": int((M // 2 - 1) // norms.max(axis=0).min()),
        "best_selectable_peak": int((M // 2 - 1) // norms.min(axis=1).max()),
        "safe_row_count_histogram": np.bincount(safe.sum(axis=1), minlength=3).tolist(),
        "unsafe_probe_mismatches": sum(r[1] for r in rows),
    }


def trained_screen():
    source = "reports/statistics/2026-12-27-winograd-carry/winograd-carry.json"
    baseline = json.loads(Path(source).read_text())
    size, = unpack("<Q", read_range(0, 8))
    raw = read_range(8, size)
    assert sha256(raw).hexdigest() == baseline["header"]
    assert REVISION == baseline["revision"]
    header = json.loads(raw)
    report = {}
    for name, peak in zip(NAMES, (13, 15, 16, 16, 14), strict=True):
        prior = baseline["layers"][name]
        assert peak == prior["returns"]["parity"]["fixed7"]
        first, end = header[name]["data_offsets"]
        raw = read_range(8 + size + first, end - first)
        assert sha256(raw).hexdigest() == prior["sha256"]
        weights = np.frombuffer(raw, "<f4").astype(np.float64).reshape(128, 128, 3, 3)
        scale = np.abs(weights).max(axis=(1, 2, 3), keepdims=True) / 7
        codes = np.rint(weights / scale).astype(np.int64)
        report[name] = dict(peak=peak, sha256=prior["sha256"],
                            horizontal=axis_screen(codes, peak),
                            vertical=axis_screen(codes.swapaxes(-1, -2), peak))
    return report


if __name__ == "__main__":
    result = dict(complete=complete_domain(), revision=REVISION, trained=trained_screen())
    Path("paired-inverse.json").write_text(json.dumps(result, indent=2) + "\n")
