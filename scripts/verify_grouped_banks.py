"""Exact full-column-rank certificates for groups and shared filter programs."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from verify_dense_operands import MODEL, REVISION, TRANSFER, URL, coded_layers

SOURCE = Path("reports/statistics/2026-12-27-dense-operands/dense-operands.json")
MODULI = (65521, 65537)
CHANNELS = 128
GROUP = 14


def lower_rank(matrix, modulus):
    """Eliminate only with unit pivots. A full minor lifts to the integers."""
    m = np.asarray(matrix, dtype=np.int64) % modulus
    rank = 0
    for col in range(m.shape[1]):
        pivots = np.flatnonzero(m[rank:, col])
        if not len(pivots):
            continue
        row = rank + int(pivots[0])
        if row != rank:
            m[[rank, row]] = m[[row, rank]]
        tail = m[rank, col + 1:]
        tail *= pow(int(m[rank, col]), -1, modulus)
        tail %= modulus
        # Both factors below are residues. Their product fits in signed int64.
        block = m[rank + 1:, col + 1:]
        block -= m[rank + 1:, col, None] * tail
        block %= modulus
        rank += 1
        if rank == m.shape[0]:
            break
    return rank


def certify(matrix):
    matrix = np.asarray(matrix, dtype=np.int64)
    ranks = []
    for prime in MODULI:
        ranks.append(lower_rank(matrix, prime))
        if ranks[-1] == matrix.shape[1]:
            break
    return ranks


def summarize(attempts, target):
    return dict(target=target, tests=len(attempts),
                full=sum(max(a) == target for a in attempts),
                retries=sum(len(a) > 1 for a in attempts),
                minimum=min(max(a) for a in attempts),
                exceptions={i: a for i, a in enumerate(attempts)
                            if a[0] != target})


def groups(codes):
    attempts = []
    for start in range(CHANNELS):
        channels = (np.arange(GROUP) + start) % CHANNELS
        block = codes[:, channels].reshape(CHANNELS, -1)
        attempts.append(certify(block))
    return summarize(attempts, 9 * GROUP)


def reader():
    limit = 7 * (9 * 48 + 22 * 8)
    for y in range(-limit, limit + 1):
        # The two signed bytes that give a half-integer before rounding.
        first = (64 - y) % 128 - 128
        ties = [y + first, y + first + 128]
        assert all(x % 128 == 64 for x in ties)
        outputs = [round(x / 128) for x in ties]
        assert all(-128 < z < 127 and z % 2 == 0 for z in outputs)
        assert sorted(x - 128 * z for x, z in zip(ties, outputs)) == [-64, 64]
    return dict(magnitude=limit, integers=2 * limit + 1, ties_per_value=2)


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    assert certify([[1, 2], [2, 4], [3, 6]]) == [1, 1]
    assert certify([[0, 1], [1, 0]]) == [2]
    assert certify([[MODULI[0]]]) == [0, 1]
    assert 9 * GROUP <= CHANNELS < 9 * (GROUP + 1)
    ref = json.loads(SOURCE.read_text())
    transfer = f"https://huggingface.co/{MODEL}/resolve/{TRANSFER}/vae/diffusion_pytorch_model.safetensors"
    data = dict(moduli=MODULI, reader=reader(), individual=[])
    banks = []
    for cohort, url, revision in (("development", URL, REVISION), ("transfer", transfer, TRANSFER)):
        frozen = ref[cohort]
        assert frozen["revision"] == revision
        for layer, _, _, codes, _ in coded_layers(url, frozen):
            assert codes.shape == (128, 128, 3, 3)
            digest = sha256(codes.astype("i1").tobytes()).hexdigest()
            assert digest == frozen["layers"][layer]["codes"]
            result = dict(cohort=cohort, layer=layer, codes=digest, **groups(codes))
            data["individual"].append(result)
            banks.append(codes.reshape(CHANNELS, -1))
            print(cohort, layer, result["full"], flush=True)
    assert len(banks) == 10
    attempts = []
    for omit in range(10):
        stack = np.vstack(banks[:omit] + banks[omit + 1:])
        assert stack.shape == (1152, 1152)
        attempts.append(certify(stack))
        print("omitted", omit, attempts[-1], flush=True)
    data["omit_one"] = summarize(attempts, 1152)
    Path("grouped-banks.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
