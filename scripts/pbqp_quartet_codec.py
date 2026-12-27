"""Fixed-width filter encodings and weight-only initialization for PBQP."""

from functools import lru_cache
from itertools import combinations, product

import numpy as np
import torch

from pbqp_codecs import grouped, kernels


LIMIT = {"dense":4, "hybrid":7, "sparse":7, "pair12":12, "ball":8, "tap4":8}


@lru_cache(maxsize=5)
def alphabet(domain):
    rows = []
    if domain == "dense":
        rows.extend(product(range(-4, 4), repeat=4))
    if domain == "hybrid":
        rows.extend(product(range(-3, 4), repeat=4))
    if domain == "ball":
        rows.extend(v for v in product(range(-8, 9), repeat=4) if sum(map(abs, v)) <= 8)
    if domain in ("hybrid", "sparse", "pair12"):
        limit = LIMIT[domain]
        for i, j in combinations(range(4), 2):
            for a, b in product(range(-limit, limit+1), repeat=2):
                v = [0]*4
                v[i], v[j] = a, b
                rows.append(v)
    # Different supports can give the same code when a retained value
    # rounds to zero. Prefer the lowest index, including dense aliases.
    assert len(rows) == {"dense": 4096, "hybrid": 3751, "sparse": 1350,
                         "pair12": 3750, "ball": 3649}[domain]
    table = np.array(rows, np.int16)
    inverse = np.full((2*LIMIT[domain]+1,)*4, -1, np.int32)
    for i, v in enumerate(rows):
        key = tuple(a+LIMIT[domain] for a in v)
        if inverse[key] == -1:
            inverse[key] = i
    return table, inverse


def encode(code, scale, domain):
    if domain == "tap4":
        from pbqp_int4 import pack
        return pack(code, scale, per_tap=True)
    if domain == "int4":
        from pbqp_int4 import pack
        return pack(code, scale)
    _, inverse = alphabet(domain)
    assert int(code.abs().max()) <= LIMIT[domain]
    z = code.numpy().reshape(-1, 4).T
    index = inverse[tuple(z+LIMIT[domain])]
    assert np.all((0 <= index) & (index < 4096))
    p, q = index.reshape(-1, 2).T
    stream = np.stack((p, (p >> 8) | (q << 4), q >> 4), axis=1)
    return scale.numpy().astype("<f2").tobytes()+stream.astype(np.uint8).tobytes()


def decode(data, domain):
    if domain == "tap4":
        from pbqp_int4 import unpack
        return unpack(data, per_tap=True)
    if domain == "int4":
        from pbqp_int4 import unpack
        return unpack(data)
    assert len(data) == 14976
    n = 64*9
    scale = np.frombuffer(data, dtype="<f2", count=n).astype(np.float32)
    bulk = np.frombuffer(data, dtype=np.uint8, offset=n*2).astype(np.int32)
    a, b, c = bulk.reshape(-1, 3).T
    index = np.stack((a | ((b & 15) << 8), (b >> 4) | (c << 4)), axis=1)
    if domain == "adaptive":
        # The sign selects the tap dictionary, never the sign of a weight.
        if not (np.isfinite(scale).all() and (scale != 0).all()):
            raise ValueError("invalid tagged scale")
        code = np.empty((n, 64), np.int16)
        for mask, family in ((scale > 0, "hybrid"), (scale < 0, "ball")):
            table, _ = alphabet(family)
            chosen = index.reshape(n, 16)[mask]
            if (chosen >= len(table)).any():
                raise ValueError("index outside tap dictionary")
            code[mask] = table[chosen].reshape(len(chosen), 64)
        w = code*np.abs(scale[:, None])
    else:
        table, _ = alphabet(domain)
        assert index.max() < len(table)
        w = table[index].reshape(n, 64)*scale[:, None]
    return kernels(torch.from_numpy(w))


def nearest(w, step, domain):
    raw = (w/step).round()
    if domain == "tap4":
        return raw.clamp(-8, 7)
    if domain == "dense":
        return raw.clamp(-4, 3)
    if domain == "ball":
        # Adding one unit to a magnitude m decreases the error by
        # 2*step*(abs(w)-(m+.5)*step). The gains in a column decrease.
        # Greedily take up to eight largest positive gains per group.
        magnitude = torch.zeros_like(raw)
        for _ in range(8):
            gain, position = (w.abs()-(magnitude+.5)*step).max(dim=-1, keepdim=True)
            magnitude.scatter_add_(-1, position, (gain > 0).to(raw.dtype))
        return magnitude*w.sign()
    width = 12 if domain == "pair12" else 7
    wide = raw.clamp(-width, width)
    if domain == "wide":
        return wide
    # Retain positions with greatest error reduction from zero.
    gain = wide*step*(2*w-wide*step)
    order = gain.argsort(dim=-1, descending=True, stable=True)
    sparse = wide.scatter(-1, order[..., 2:], 0)
    if domain in ("sparse", "pair12"):
        return sparse
    dense = raw.clamp(-3, 3)
    diff = (dense*step-w).square()-(sparse*step-w).square()
    return torch.where(diff.sum(dim=-1, keepdim=True) <= 0, dense, sparse)


def initialize(weight, domain):
    w = grouped(weight)
    peak = w.abs().amax(dim=(2, 3), keepdim=True)
    # Keep the original 32 candidates. For the twelve-level control
    # extend the upper end by five levels to include its peak step.
    best = torch.full_like(peak, float("inf"))
    code = torch.zeros_like(w)
    scale = torch.zeros_like(peak)
    for n in range(6, 58 if domain == "pair12" else 38):
        step = (peak/(n/4)).half().clamp_min(2**-24).float()
        candidate = nearest(w, step, domain)
        error = (candidate*step-w).square().sum(dim=(2, 3), keepdim=True)
        improve = error < best
        best = torch.minimum(best, error)
        scale = torch.where(improve, step, scale)
        code = torch.where(improve, candidate, code)
    assert torch.isfinite(scale).all() and (scale > 0).all()
    return code.int(), scale.half()
