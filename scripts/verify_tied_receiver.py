"""Affine identifiability at the output of a tied quantized residual."""

from collections import defaultdict
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np

from dense_operand_certificate import determinant
from sd15_shapes import MODEL, REVISION as TRANSFER
from trained_spatial_precision import REVISION, URL
from verify_dense_operands import coded_layers


def code(numerator, denominator, even=True):
    """Integer-only positive half-line, round then clip."""
    if numerator <= 0:
        return 0
    q, remainder = divmod(numerator, denominator)
    up = 2 * remainder > denominator or (
        2 * remainder == denominator and (not even or q % 2 == 1)
    )
    return min(127, q + int(up))


def small_controls():
    """Find four active signed samples summing to zero by exhaustive enumeration."""
    normals = []
    baseline, away, fractional = [], [], []
    moved, moved_away, moved_fractional = [], [], []
    for x, y in product(range(-10, 11), repeat=2):
        z = x + 5 * y
        c = code(z, 4)
        baseline.append(c)
        moved.append(code(z * 1001, 4000))
        away.append(code(z, 4, False))
        moved_away.append(code(z * 1001, 4000, False))
        fractional.append(code(2 * z + 1, 8))
        moved_fractional.append(code((2 * z + 1) * 1001, 8000))
        if z > 0 and z % 4 == 2:
            sign = 1 if 4 * c > z else -1
            normals.append((sign * x, sign * y, sign))
    assert moved_away == away and moved_fractional == fractional
    assert max(abs(a - b) for a, b in zip(moved, baseline)) == 1
    pairs = defaultdict(list)
    for a, b in combinations(normals, 2):
        key = tuple(x + y for x, y in zip(a, b))
        for c, d in pairs[tuple(-x for x in key)]:
            if determinant([a, b, c]):
                return dict(points=len(baseline), active=len(normals),
                            signed_normals=(a, b, c, d),
                            changed=sum(x != y for x, y in zip(baseline, moved)),
                            away_changes=0, fractional_changes=0, max_difference=1)
        pairs[key].append((a, b))
    raise AssertionError("no spanning zero sum")


def represent(weights, indexes, target, d):
    """Consume larger magnitudes first. The final unit run closes the residue."""
    vector = np.zeros_like(weights)
    remaining = abs(target)
    sign = -1 if target < 0 else 1
    for i in indexes:
        value = int(weights[i])
        take = min(d, remaining // abs(value))
        vector[i] = sign * take * (1 if value > 0 else -1)
        remaining -= take * abs(value)
        if remaining == 0:
            break
    assert not remaining and weights @ vector == target
    return vector


def certify(weights, center, peak):
    """One constructive certificate covers all biases in the interval."""
    d = peak // 2
    v = weights.copy()
    v[center] += 256
    magnitude = np.abs(weights)
    magnitude[center] = 0
    indexes = np.flatnonzero(magnitude)
    indexes = indexes[np.argsort(-magnitude[indexes])]
    units = indexes[magnitude[indexes] == 1]
    margins = (d * len(units) - 7, d * int(magnitude.sum()) - 263)
    if min(margins) < 0:
        return margins, False

    # Center-changing tangent and two neighboring ties.
    h = represent(v, indexes, -int(v[center]), d)
    h[center] = 1
    step = represent(v, units, -int(weights[center]), d)
    step[center] = 1
    assert v @ h == 0 and v @ step == 256

    # All other tangents are signed unit exchanges or have a distinct
    # nonunit pivot. Verify one correction per coefficient value.
    covered = len(units) - 1
    for a in range(-7, 8):
        if abs(a) == 1:
            continue
        affected = np.flatnonzero((weights == a) & (np.arange(v.size) != center))
        if affected.size:
            delta = represent(v, units, -a, d)
            assert np.all(delta[affected] == 0)
            assert v @ delta + a == 0 and np.abs(delta).max() <= d
            covered += len(affected)
    assert covered + 1 == len(weights) - 1
    for bias in (-128, 0, 128):
        x = represent(v, indexes, 384 - int(v[center]) - bias, d)
        x[center] = 1
        assert np.abs(x).max() <= d
        for anchor, target in ((x - step, 128), (x, 384), (x + step, 640),
                               (x - h, 384), (x + h, 384)):
            assert np.abs(anchor).max() <= peak
            actual = int(v @ anchor) + bias
            assert actual == target
            assert code(actual, 256) == (0 if target == 128 else 2)
    return margins, True


def main():
    source = "reports/statistics/2026-12-27-dense-operands/dense-operands.json"
    baseline = json.loads(Path(source).read_text())
    transfer = f"https://huggingface.co/{MODEL}/resolve/{TRANSFER}/vae/diffusion_pytorch_model.safetensors"
    result = {"small": small_controls()}
    for key, url, revision in (("development", URL, REVISION), ("transfer", transfer, TRANSFER)):
        ref = baseline[key]
        assert ref["revision"] == revision
        result[key] = {}
        for name, _, _, codes, peak in coded_layers(url, ref):
            prior = ref["layers"][name]
            assert peak == prior["peak"]
            assert sha256(codes.astype("i1").tobytes()).hexdigest() == prior["codes"]
            checks = [certify(row.ravel(), j * 9 + 4, peak) for j, row in enumerate(codes)]
            result[key][name] = dict(peak=peak, minimum_slacks=[
                min(m[i] for m, ok in checks) for i in range(2)
            ], certified=sum(ok for _, ok in checks),
               excluded=[j for j, (_, ok) in enumerate(checks) if not ok])
    Path("tied-receiver.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
