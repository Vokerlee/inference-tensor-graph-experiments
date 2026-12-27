"""Snap tap scales to a row lattice that survives expansion to native INT8."""

import numpy as np
import torch

from pbqp_codecs import grouped
from pbqp_quartet_codec import initialize, nearest


def aligned(weight, domain, limit):
    """Minimize the scale-only discrepancy, then reselect codes on that grid."""
    initial, steps = initialize(weight, domain)
    max_coeff = 4 if domain == "dense" else 7
    cap = limit//max_coeff
    assert limit in (63, 127) and cap <= 31
    desired = steps.reshape(64, 9).double()
    # Use a common scale m*2^e with 32 <= m <= 63. Its product
    # with a positive multiplier <= 31 has at most 11 significant
    # binary digits and lies on the integer lattice of FP16 subnormals.
    peak = desired.amax(dim=1, keepdim=True)
    e = (peak.div(cap).log2().floor()-5).clamp(min=-24)
    quantum = torch.exp2(e)
    alpha = quantum*torch.arange(32, 64, dtype=torch.float64)
    alpha = torch.cat((alpha/2, alpha, alpha*2), dim=1)
    alpha = alpha.clamp_min(32*2**-24)
    mult = (desired[:, None, :]/alpha[:, :, None]).round().clamp(1, cap)
    grid = alpha[:, :, None]*mult
    norm = initial.double().square().sum(dim=(2, 3))
    residual = ((grid-desired[:, None, :]).square()*norm[:, None, :]).sum(dim=2)
    selected = grid[torch.arange(64), residual.argmin(dim=1)]
    snapped = selected.half()
    assert torch.isfinite(snapped).all() and torch.equal(snapped.double(), selected)
    snapped = snapped.reshape_as(steps)
    code = nearest(grouped(weight), snapped.float(), domain).int()
    return code, snapped


def byte_grid(weight, limit):
    """The row gcd yields the smallest peak integer among exact expansions."""
    data = weight.detach().numpy().astype(np.float64)*2**24
    ticks = data.astype(np.int64)
    assert np.array_equal(data, ticks)
    step = np.gcd.reduce(np.abs(ticks.reshape(64, -1)), axis=1).clip(min=1)
    codes = ticks//step[:, None, None, None]
    feasible = (np.abs(codes) <= limit).all(axis=(1, 2, 3))
    if not feasible.all():
        return int(feasible.sum()), None
    scale = torch.from_numpy((step*2.**-24).astype(np.float32))
    w = torch.from_numpy(codes.astype(np.int8))
    assert torch.equal(weight, scale[:, None, None, None]*w)
    return 64, (scale, w)
