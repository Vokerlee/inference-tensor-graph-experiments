"""Evaluate the numerical target independently of the score wire format."""

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from score_packet import TABLE, alphabet_test, packet_test, streaming_test

ARCHIVE = Path("reports/statistics/2026-12-04-attention-mass-transfer/"
               "results/attention-mass-transfer-v2-20261204")


def normalize(weights):
    return weights / weights.sum(axis=-1, keepdims=True)


def reconstructions(p, offset):
    real = p / p.max(axis=1, keepdims=True)
    # The common absolute logit is unavailable. Test two explicit lattice origins.
    positive = p > 0
    logs = np.log2(p, where=positive, out=np.zeros_like(p))
    score = np.where(positive, np.rint(8 * logs + offset), -100000).astype(np.int64)
    maximum = score.max(axis=1, keepdims=True)
    gap = maximum - score
    target = TABLE[np.minimum(64, gap)]
    recovered = np.zeros_like(target)
    tile = np.zeros_like(p)
    floating = np.zeros_like(p)
    running = np.zeros_like(p)
    current = None
    for start in range(0, p.shape[1], 128):
        span = slice(start, start + 128)
        top = score[:, span].max(axis=1, keepdims=True)
        local = np.minimum(64, top - score[:, span])
        shift = maximum - top
        recovered[:, span] = TABLE[np.minimum(64, local + shift)]
        tile[:, span] = TABLE[local] * np.exp2(-shift / 8)
        floating[:, span] = np.where(local == 64, 0, np.exp2(-(local + shift) / 8))
        current = top if current is None else np.maximum(current, top)
        running[:, span] = (TABLE[np.minimum(64, current - score[:, span])]
                            * np.exp2((current - maximum) / 8))
    assert np.array_equal(recovered, target)
    return {
        "grid": normalize(np.exp2(-gap / 8)),
        "coeff127": normalize(np.rint(real * 127)),
        "coeff255": normalize(np.rint(real * 255)),
        "target": normalize(recovered),
        "block": normalize(tile),
        "running": normalize(running),
        "float_packet": normalize(floating),
    }


def stats(values):
    return dict(zip(("median", "p95", "max"), np.quantile(values, [0.5, 0.95, 1]).tolist()))


def cohort(path, offset):
    errors, distances, missing = (defaultdict(list) for _ in range(3))
    energy = 0.0
    sizes = set()
    with np.load(path, allow_pickle=False) as archive:
        heads = sorted(key[:-2] for key in archive if key.endswith("-p"))
        for head in heads:
            p = normalize(archive[head + "-p"].astype(np.float64))
            v = archive[head + "-v"].astype(np.float64)
            assert p.ndim == v.ndim == 2 and p.shape[1] == v.shape[0]
            sizes.add((p.shape[1], v.shape[1]))
            reference = p @ v
            energy += np.square(reference).sum()
            controls = reconstructions(p, offset)
            for name, result in controls.items():
                errors[name].extend(np.linalg.norm((result - p) @ v, axis=1))
                distances[name].extend(np.abs(result - p).sum(axis=1) / 2)
                missing[name].extend(np.where(result == 0, p, 0).sum(axis=1))
            delta = controls["target"] - controls["grid"]
            errors["after_grid"].extend(np.linalg.norm(delta @ v, axis=1))
    records = {key: dict(relative=float(np.linalg.norm(vals) / np.sqrt(energy)),
                         row_norm=stats(vals)) for key, vals in errors.items()}
    for key in controls:
        records[key].update(removed_mass=stats(missing[key]), tv=stats(distances[key]))
    return dict(head_calls=len(heads), rows=len(errors["grid"]), shapes=sorted(sizes),
                coefficient_dominates=records["after_grid"]["relative"] > records["grid"]["relative"],
                floating_improves=records["float_packet"]["relative"] < records["target"]["relative"],
                methods=records)


def main():
    report = dict(alphabet=alphabet_test(), packet=packet_test(), streaming=streaming_test())
    for resolution in [256, 512]:
        path = ARCHIVE / f"resolution-{resolution}.npz"
        report[str(resolution)] = {"sha256": sha256(path.read_bytes()).hexdigest(),
                                   "zero": cohort(path, 0), "half": cohort(path, 0.5)}
    Path("score-phase.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
