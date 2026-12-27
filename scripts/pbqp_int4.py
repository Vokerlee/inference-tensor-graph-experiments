"""Per-channel storage cost control with all sixteen signed nibble values."""

from functools import partial

import numpy as np
import torch

from pbqp_codecs import grouped, kernels
from pbqp_correlations import correlated
from pbqp_feedback import causal
from pbqp_quartet import fit


def initialize(weight, domain):
    """Same step candidates as dense three-bit codes, shared across the row."""
    assert domain == "int4"
    source = grouped(weight)
    peak = source.abs().amax(dim=(1, 2, 3), keepdim=True)
    best = torch.full_like(peak, float("inf"))
    chosen = torch.zeros_like(source)
    scale = torch.zeros_like(peak)
    for n in range(6, 38):
        step = (peak/(n/4)).half().clamp_min(2**-24).float()
        code = (source/step).round().clamp(-8, 7)
        error = (code*step-source).square().sum(dim=(1, 2, 3), keepdim=True)
        improve = error < best
        chosen = torch.where(improve, code, chosen)
        scale = torch.where(improve, step, scale)
        best = torch.minimum(best, error)
    return chosen.int(), scale.half().repeat(1, 9, 1, 1)


def pack(code, scale):
    steps = scale.numpy().reshape(64, 9)
    assert np.all(steps == steps[:, :1])
    q = code.numpy().reshape(-1, 2)
    assert np.all((-8 <= q) & (q <= 7))
    data = (q[:, 0]+8) | ((q[:, 1]+8) << 4)
    return steps[:, 0].astype("<f2").tobytes()+data.astype(np.uint8).tobytes()


def unpack(data):
    if len(data) != 18560:
        raise ValueError("invalid INT4 length")
    scale = np.frombuffer(data, "<f2", count=64).astype(np.float32)
    raw = np.frombuffer(data, np.uint8, offset=128)
    q = np.stack((raw & 15, raw >> 4), axis=1).reshape(64, 576).astype(np.int16)-8
    return kernels(torch.from_numpy(q*scale[:, None]))


def fit_dense(program, layer, dense, current, skip, pos, domain, sweeps, solver):
    original = grouped(layer.weight).double().flatten(1).numpy()
    feedback = partial(causal, solver, original, "block")
    return fit(program, layer, dense, current, skip, pos, domain, sweeps,
               feedback, initializer=initialize, statistics=correlated)
