"""Spend space saved on per-tap steps on wider weight indices."""

import numpy as np
import torch

from pbqp_codecs import kernels
from pbqp_quartet_codec import alphabet


ROWS = 64
TAPS = 9
GROUPS = ROWS*TAPS
SIZE = 14976
# Two bytes per row and half a byte per tap. A 64-weight upgrade
# consumes eight bytes. No dictionary or side table travels with the file.
HEADER = ROWS*2+GROUPS//2
BUDGET = (SIZE-HEADER-GROUPS*24)//8
assert BUDGET == 92


def encode(base, mult, hot, cold, wide):
    """Positive tags denote 12-bit indices and high-bit tags four-bit weights."""
    alpha = np.asarray(base, dtype="<f2")
    np.testing.assert_array_equal(alpha.astype(np.float64), base)
    assert np.isfinite(alpha).all() and (alpha > 0).all()
    assert hot.shape == mult.shape == (ROWS, TAPS) and hot.sum() <= BUDGET
    assert (mult >= 1).all() and (mult <= 7).all()
    kinds = (mult+8*hot).astype(np.uint8).reshape(-1, 2)
    header = alpha.tobytes()+(kinds[:, 0] | kinds[:, 1] << 4).tobytes()
    assert len(header) == HEADER
    # Keep two contiguous streams. The tags specify their lengths and merge order.
    _, inverse = alphabet("ball")
    indices = inverse[tuple(cold[~hot].reshape(-1, 4).T+8)]
    assert np.all((0 <= indices) & (indices < 3649))
    p, q = indices.reshape(-1, 2).T
    stream = np.stack((p, (p >> 8) | (q << 4), q >> 4), axis=1)
    pairs = wide[hot].reshape(-1, 2)
    assert np.all((-8 <= pairs) & (pairs <= 7))
    nibbles = (pairs[:, 0]+8) | ((pairs[:, 1]+8) << 4)
    raw = header+stream.astype(np.uint8).tobytes()+nibbles.astype(np.uint8).tobytes()
    assert SIZE-len(raw) == 8*(BUDGET-hot.sum())
    return raw.ljust(SIZE, b"\0")


def decode(raw):
    if len(raw) != SIZE:
        raise ValueError("invalid filter length")
    alpha = np.frombuffer(raw, "<f2", count=ROWS).astype(np.float32)
    pairs = np.frombuffer(raw, np.uint8, count=GROUPS//2, offset=2*ROWS)
    tags = np.stack((pairs & 15, pairs >> 4), axis=1).reshape(ROWS, TAPS)
    hot = tags >= 8
    count = int(hot.sum())
    if (count > BUDGET or np.any((tags & 7) == 0) or
            not (np.isfinite(alpha).all() and (alpha > 0).all())):
        raise ValueError("invalid group metadata")
    size = 24*(GROUPS-count)
    triples = np.frombuffer(raw, np.uint8, count=size, offset=HEADER)
    a, b, c = triples.astype(np.int32).reshape(-1, 3).T
    indices = np.stack((a | ((b & 15) << 8), (b >> 4) | (c << 4)), axis=1)
    dictionary, _ = alphabet("ball")
    if np.any(indices >= len(dictionary)):
        raise ValueError("invalid magnitude-budget code")
    code = np.empty((ROWS, TAPS, 64), np.int16)
    code[~hot] = dictionary[indices].reshape(-1, 64)
    values = np.frombuffer(raw, np.uint8, count=32*count, offset=HEADER+size)
    code[hot] = np.stack((values & 15, values >> 4), axis=1).reshape(count, 64).astype(np.int16)-8
    if any(raw[HEADER+size+32*count:]):
        raise ValueError("nonzero filter padding")
    scaled = code*(tags[:, :, None] & 7)
    assert np.max(np.abs(scaled)) <= 56
    return kernels(torch.from_numpy(scaled.astype(np.float32)*alpha[:, None, None]))
