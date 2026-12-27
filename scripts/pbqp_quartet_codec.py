"""Fixed-width filter encodings and weight-only initialization for PBQP."""

from functools import lru_cache
from itertools import combinations, product

import numpy as np
import torch

from pbqp_codecs import grouped, kernels


@lru_cache(maxsize=3)
def alphabet(domain):
    rows = []
    if domain == "dense":
        rows.extend(product(range(-4, 4), repeat=4))
    if domain == "hybrid":
        rows.extend(product(range(-3, 4), repeat=4))
    if domain in ("hybrid", "sparse"):
        for i, j in combinations(range(4), 2):
            for a, b in product(range(-7, 8), repeat=2):
                v = [0]*4
                v[i], v[j] = a, b
                rows.append(v)
    # Different supports can give the same code when a retained value
    # rounds to zero. Prefer the lowest index, including dense aliases.
    assert len(rows) == {"dense": 4096, "hybrid": 3751, "sparse": 1350}[domain]
    table = np.array(rows, np.int16)
    inverse = np.full((15,)*4, -1, np.int32)
    for i, v in enumerate(rows):
        key = tuple(a+7 for a in v)
        if inverse[key] == -1:
            inverse[key] = i
    return table, inverse


def encode(code, scale, domain):
    _, inverse = alphabet(domain)
    assert int(code.abs().max()) <= 7
    z = code.numpy().reshape(-1, 4).T
    index = inverse[tuple(z+7)]
    assert np.all((0 <= index) & (index < 4096))
    p, q = index.reshape(-1, 2).T
    stream = np.stack((p, (p >> 8) | (q << 4), q >> 4), axis=1)
    return scale.numpy().astype("<f2").tobytes()+stream.astype(np.uint8).tobytes()


def decode(data, domain):
    assert len(data) == 14976
    table, _ = alphabet(domain)
    n = 64*9
    scale = np.frombuffer(data, dtype="<f2", count=n).astype(np.float32)
    bulk = np.frombuffer(data, dtype=np.uint8, offset=n*2).astype(np.int32)
    a, b, c = bulk.reshape(-1, 3).T
    index = np.stack((a | ((b & 15) << 8), (b >> 4) | (c << 4)), axis=1)
    assert index.max() < len(table)
    w = table[index].reshape(n, 64)*scale[:, None]
    return kernels(torch.from_numpy(w))


def nearest(w, step, domain):
    raw = (w/step).round()
    if domain == "dense":
        return raw.clamp(-4, 3)
    wide = raw.clamp(-7, 7)
    if domain == "wide":
        return wide
    # Retain positions with greatest error reduction from zero.
    gain = wide*step*(2*w-wide*step)
    order = gain.argsort(dim=-1, descending=True, stable=True)
    sparse = wide.scatter(-1, order[..., 2:], 0)
    if domain == "sparse":
        return sparse
    dense = raw.clamp(-3, 3)
    diff = (dense*step-w).square()-(sparse*step-w).square()
    return torch.where(diff.sum(dim=-1, keepdim=True) <= 0, dense, sparse)


def initialize(weight, domain):
    w = grouped(weight)
    peak = w.abs().amax(dim=(2, 3), keepdim=True)
    # Same 32 FP16 candidates for every domain, including the 3- and
    # 7-level peak scales. Minimize unweighted SSE inside each tap.
    best = torch.full_like(peak, float("inf"))
    code = torch.zeros_like(w)
    scale = torch.zeros_like(peak)
    for n in range(6, 38):
        step = (peak/(n/4)).half().clamp_min(2**-24).float()
        candidate = nearest(w, step, domain)
        error = (candidate*step-w).square().sum(dim=(2, 3), keepdim=True)
        improve = error < best
        best = torch.minimum(best, error)
        scale = torch.where(improve, step, scale)
        code = torch.where(improve, candidate, code)
    assert torch.isfinite(scale).all() and (scale > 0).all()
    return code.int(), scale.half()
