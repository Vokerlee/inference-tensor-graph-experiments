"""Certify a tap-rank requirement after one code of receiver slack."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from verify_dense_operands import MODEL, REVISION, TRANSFER, URL, coded_layers

UNIT = 1 << 16
LIMIT = 391
SOURCE = Path("reports/statistics/2026-12-27-dense-operands/dense-operands.json")


def certify_faces(matrix, faces, dual):
    """Integer lower bounds with one column of dual weights per tested face."""
    if dual.dtype != np.int64 or np.max(np.abs(dual)) > UNIT:
        raise ValueError("invalid dual box")
    if matrix.dtype != np.int64 or np.max(np.abs(matrix)) > 7:
        raise ValueError("unexpected tap magnitude or type")
    if matrix.shape[0] > 128 or matrix.shape[1] > 9:
        raise ValueError("outside the verified integer range")
    coefficients = matrix.T @ dual
    diagonal = coefficients[faces, np.arange(len(faces))]
    off_diagonal = np.abs(coefficients).sum(axis=0) - np.abs(diagonal)
    return np.maximum(diagonal - off_diagonal, 0)


def channel_bounds(matrix):
    """Use floating arithmetic only to propose dual candidates."""
    taps = matrix.shape[1]
    faces = np.arange(taps)
    frame = np.eye(taps)
    lower = np.zeros(taps, dtype=np.int64)
    upper = np.abs(matrix).sum(axis=0) * UNIT
    for _ in range(24):
        residuals = matrix @ frame
        weights = 1 / np.sqrt(residuals**2 + (1 / 32)**2)
        gram = (weights.T[:, :, None] * matrix).transpose(0, 2, 1) @ matrix
        # A tiny positive ridge allows singular channels to supply candidates.
        rhs = np.eye(taps)[:, :, None]
        inverse_columns = np.linalg.solve(gram + 1e-8 * np.eye(taps), rhs)
        frame = inverse_columns[:, :, 0].T
        frame /= np.diag(frame).copy()
        candidates = weights * (matrix @ frame)
        if not np.isfinite(candidates).all():
            raise ArithmeticError("nonfinite dual proposal")
        scale = np.abs(candidates).max(axis=0)
        candidates /= np.where(scale > 0, scale, 1)
        dual = np.rint(UNIT * candidates).astype(np.int64)
        lower = np.maximum(lower, certify_faces(matrix, faces, dual))
    if np.any(lower > upper):
        raise AssertionError("a dual bound exceeds its unit-vector control")
    return int(lower.min()), int(upper.min())


def required_full_rank(lower, peak):
    costs = sorted(peak * value for value in lower)
    budget = len(costs) * UNIT * LIMIT
    remaining = budget
    required = len(costs)
    for cost in costs:
        if cost > remaining:
            break
        remaining -= cost
        required -= 1
    prefixes = np.cumsum(costs, dtype=np.int64)
    assert required == int(np.count_nonzero(prefixes > budget))
    return required


def controls():
    cases = {
        "identity": ([[1, 0], [0, 1]], 1),
        "deficient": ([[1, 1], [2, 2]], 0),
        "coupled": ([[1, 1], [1, -1]], 2),
    }
    for values, expected in cases.values():
        lo, hi = channel_bounds(np.array(values, dtype=np.int64))
        assert lo == expected * UNIT and lo <= hi
    assert required_full_rank([LIMIT * UNIT] * 4, 1) == 0
    assert required_full_rank([LIMIT * UNIT + 1] * 4, 1) == 1
    assert required_full_rank([2 * LIMIT * UNIT] * 4, 1) == 2


def analyze(codes, peak):
    assert codes.shape == (128, 128, 3, 3) and 3 <= peak <= 16
    values = codes.reshape(128, 128, 9)
    bounds = [
        channel_bounds(values[np.arange(128) != c, c])
        for c in range(128)
    ]
    lower, upper = zip(*bounds)
    required = required_full_rank(lower, peak)
    threshold = 128 * UNIT * LIMIT
    assert (peak * sum(lower) > threshold) == (required > 0)
    return {
        "peak": peak,
        "forced_full_rank": required,
        "uniform_upper_excluded": peak * sum(upper) <= threshold,
        "channel_minimum_bounds_scaled": bounds,
    }


def main():
    controls()
    baseline = json.loads(SOURCE.read_text())
    transfer = f"https://huggingface.co/{MODEL}/resolve/{TRANSFER}/vae/diffusion_pytorch_model.safetensors"
    result = {"unit": UNIT, "limit": LIMIT, "cohorts": {}}
    for key, url, revision in (("development", URL, REVISION), ("transfer", transfer, TRANSFER)):
        ref = baseline[key]
        assert ref["revision"] == revision
        cohort = result["cohorts"][key] = {}
        for name, _, _, codes, peak in coded_layers(url, ref):
            prior = ref["layers"][name]
            assert peak == prior["peak"]
            digest = sha256(codes.astype("i1").tobytes()).hexdigest()
            assert digest == prior["codes"]
            cohort[name] = {"codes": digest, **analyze(codes, peak)}
            print(key, name, cohort[name]["forced_full_rank"], flush=True)
        assert len(cohort) == 5
    Path("tolerant-rank.json").write_text(json.dumps(result, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
