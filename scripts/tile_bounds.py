"""Integer certificates for local column independence in retained W4 slices."""

import argparse
from hashlib import sha256
from itertools import combinations, product
import json
from math import prod
from pathlib import Path

import numpy as np


SOURCE = Path(__file__).resolve().parents[1] / "reports/statistics/2026-12-30-value-delivery"
HASH = "09e11ce2cd6f90beccc1617dd2530f916b2357a88515ab3bf5e42b13977cc989"
SIZE = 448
WIDTH = 128
SUBSETS = ["".join(s) for k in (1, 2, 3) for s in combinations("0123", k)]
COUNTS = (4, 7)
PRECISION = 1 << 19


def matrices():
    raw = (SOURCE / "value-delivery.i8").read_bytes()
    assert sha256(raw).hexdigest() == HASH
    values = np.frombuffer(raw, dtype=np.int8).reshape(2, 2, SIZE, SIZE)[:, 0]
    assert np.abs(values.astype(np.int64)).max() <= 7
    return values


def select(matrix, subset):
    tiles = [matrix[i:i + WIDTH] for i in range(0, SIZE, WIDTH)]
    return np.concatenate([tiles[int(i)] for i in subset])


def margins(matrix, coefficients):
    assert np.issubdtype(coefficients.dtype, np.signedinteger)
    assert coefficients.shape == (SIZE, matrix.shape[0])
    # Each entry is bounded by 448 * 7 * 32768. The nine-term sum fits int64.
    assert np.abs(coefficients.astype(np.int64)).max() <= 32768
    witness = coefficients.astype(np.int64) @ matrix.astype(np.int64)
    diagonal = np.diag(witness).copy()
    np.fill_diagonal(witness, 0)
    largest = np.partition(np.abs(witness), -9, axis=1)[:, -9:]
    return diagonal - largest.sum(axis=1)


def candidate(matrix):
    left = np.linalg.pinv(matrix.astype(np.float64))
    projector = left @ matrix
    initial = np.diag(projector).copy()
    if np.any(initial <= 0):
        empty = np.zeros_like(left, dtype="<i2")
        return empty, {"rows": matrix.shape[0], "updates": 0, "minimum_margin": 0,
                       "bad_rows": SIZE, "zero_column": True}
    # Keep one row per input coordinate. Project onto the row space with
    # unit diagonal, then cap off-diagonal entries before the next step.
    coeff = left / initial[:, None]
    current = coeff @ matrix
    for step in range(129):
        diagonal = np.diag(current).copy()
        other = np.abs(current)
        np.fill_diagonal(other, 0)
        slack = diagonal - np.partition(other, -9, axis=1)[:, -9:].sum(axis=1)
        if slack.min() > 0.0005 or step == 128:
            scale = np.minimum(PRECISION, 32767 / np.abs(coeff).max(axis=1))
            rounded = np.rint(coeff * scale[:, None])
            assert np.abs(rounded).max() <= 32767
            fixed = rounded.astype("<i2")
            residual = margins(matrix, fixed)
            if residual.min() > 0 or step == 128:
                return fixed, {
                    "rows": matrix.shape[0], "updates": step,
                    "minimum_margin": int(residual.min()),
                    "bad_rows": int((residual <= 0).sum()),
                }
        clipped = np.clip(current, -0.104, 0.104)
        np.fill_diagonal(clipped, 1)
        coeff = clipped @ left
        correction = (1 - np.diag(coeff @ matrix)) / initial
        coeff += correction[:, None] * left
        current = coeff @ matrix
    raise AssertionError("Iteration cap was not applied")


def minimum_visits(sets, count):
    # Larger totals need not be checked. Three choices per bank already
    # cover a necessary count of at most seven on one slice.
    def admissible(visits):
        options = [v * v // 4 for v in visits]
        return all(prod(options[int(i)] for i in key) >= count for key in sets)

    choices = (v for v in product(range(2, 7), repeat=4) if admissible(v))
    best = min(choices, key=lambda v: (sum(v), v))
    return {"lower": sum(best), "relaxation_minimizer": list(best)}


def decisions(sets, count):
    singles = [key for key in sets if len(key) == 1]
    return {
        "independent_inputs": minimum_visits(singles, count),
        "common_inputs": minimum_visits([*sets, "0123"], count),
    }


def search(root):
    records = []
    arrays = {}
    for block, matrix in enumerate(matrices()):
        results = {}
        accepted = {}
        for subset in SUBSETS:
            coefficients, record = candidate(select(matrix, subset))
            results[subset] = record
            if record["bad_rows"] == 0:
                accepted[subset] = coefficients
        # A certificate on fewer rows also certifies every superset.
        for key in accepted:
            if not any(set(other) < set(key) for other in accepted):
                arrays[f"block{block}_{key}"] = accepted[key]
        records.append({
            "checks": results,
            "direct": sorted(accepted),
            "bounds": decisions(accepted, COUNTS[block]),
        })
    np.savez_compressed(root / "tile-witnesses.npz", **arrays)
    data = {"source_sha256": HASH, "blocks": records}
    (root / "tile-bounds.json").write_text(json.dumps(data, indent=2) + "\n")


def verify(root):
    data = json.loads((root / "tile-bounds.json").read_text())
    assert data["source_sha256"] == HASH
    assert len(data["blocks"]) == 2
    with np.load(root / "tile-witnesses.npz", allow_pickle=False) as archive:
        for i, matrix in enumerate(matrices()):
            record = data["blocks"][i]
            prefix = f"block{i}_"
            seeds = []
            for name in archive.files:
                if not name.startswith(prefix):
                    continue
                key = name[len(prefix):]
                assert key in SUBSETS and archive[name].dtype == np.dtype("<i2")
                gap = int(margins(select(matrix, key), archive[name]).min())
                assert gap > 0 and gap == record["checks"][key]["minimum_margin"]
                seeds.append(key)
            proved = [k for k in SUBSETS if any(set(base) <= set(k) for base in seeds)]
            assert set(record["direct"]) <= set(proved)
            bounds = decisions(proved, COUNTS[i])
            assert bounds == record["bounds"]
            failed = {k: v["bad_rows"] for k, v in record["checks"].items() if v["bad_rows"]}
            print("block", i, "certificates", sorted(seeds), "failed", failed)
            print("bounds", bounds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not args.verify:
        args.directory.mkdir(exist_ok=True, parents=True)
        search(args.directory)
    verify(args.directory)
