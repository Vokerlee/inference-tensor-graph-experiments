"""Choose a compatible 12-bit dictionary independently per row or jointly across taps."""

import hashlib
from itertools import product
import time

import numpy as np
import torch
import torch.nn.functional as F

from pbqp_codecs import activation, grouped, kernels
from pbqp_correlations import correlated
from pbqp_feedback import causal
from pbqp_lattice import aligned, byte_grid
from pbqp_quartet_codec import decode, encode, nearest


FAMILIES = ("hybrid", "ball")
PATTERNS = np.array(list(product((0, 1), repeat=9)), np.float64)


def packet(choices, codes, steps):
    """Reuse the sign of each positive binary16 step to mark a magnitude-budget tap."""
    tags = choices.reshape(64*9)
    signed = np.where(tags, -1, 1)*steps.numpy().reshape(-1)
    stream = np.zeros((64*9, 24), np.uint8)
    for i, family in enumerate(FAMILIES):
        data = encode(codes[i], steps, family)
        groups = np.frombuffer(data, np.uint8, offset=64*9*2).reshape(64*9, 24)
        stream[tags == i] = groups[tags == i]
    return signed.astype("<f2").tobytes()+stream.tobytes()


def descend(scores):
    """Start at each anchor and take the best strict single-bit move until stable."""
    row = np.arange(len(scores))
    current = np.zeros(len(scores), dtype=int)
    bits = 1 << np.arange(8, -1, -1)
    while True:
        candidates = current[:, None] ^ bits
        neighbor_cost = scores[row[:, None], candidates]
        best = candidates[row, neighbor_cost.argmin(axis=1)]
        improve = scores[row, best] < scores[row, current]
        if not improve.any():
            return current
        current[improve] = best[improve]


def best_switch(gram, cross, energy, anchor, alternate, valid, verify, *, local=False):
    """Return all 64 small binary quadratic optima and a separable control."""
    base = anchor.reshape(64, 576)
    delta = (alternate-anchor).reshape(64, 9, 64)
    field = base@gram-cross
    cost = ((field-cross)*base).sum(axis=1)+energy
    linear = 2*(delta*field.reshape(delta.shape)).sum(axis=2)
    by_tap = gram.reshape(9, 64, 9, 64)
    # Coupling[r,i,j] = delta[r,i]^T H[i,j] delta[r,j].
    coupling = np.einsum("ria,iajb,rjb->rij", delta, by_tap, delta, optimize=True)
    scores = (linear@PATTERNS.T
              + np.einsum("ki,rij,kj->rk", PATTERNS, coupling, PATTERNS, optimize=True))
    scores[(~valid).astype(np.float64)@PATTERNS.T > 0] = np.inf
    scores += cost[:, None]
    row = np.arange(64)
    winner = scores.argmin(axis=1)
    unary = linear+np.diagonal(coupling, axis1=1, axis2=2)
    greedy = ((unary < 0) & valid).astype(int)@(1 << np.arange(8, -1, -1))
    # Score the independently chosen switches under the real joint cost.
    greedy[scores[row, greedy] >= cost] = 0
    if verify:
        # Enumerate original 576-variable quadratic for a full row,
        # independently of the 9-variable projection and its signs.
        w = base[0]+(PATTERNS[:, :, None]*delta[0]).reshape(512, 576)
        direct = ((w@gram-2*cross[0])*w).sum(axis=1)+energy[0]
        feasible = np.all((PATTERNS == 0) | valid[0], axis=1)
        np.testing.assert_array_equal(feasible, np.isfinite(scores[0]))
        np.testing.assert_allclose(direct[feasible], scores[0, feasible], atol=1e-10, rtol=1e-9)
    patterns = dict(row=np.zeros(64, int), separate=greedy, joint=winner)
    if local:
        patterns["descent"] = descend(scores)
    return {key:(scores[row, index], PATTERNS[index].astype(bool))
            for key, index in patterns.items()}


def fit_switches(mode, program, layer, dense, current, skip, pos, domain, sweeps, solver):
    assert domain == "adaptive" and sweeps == 1
    started = time.perf_counter_ns()
    x = activation(current, pos != 0)
    target = F.conv2d(dense.double(), layer.weight.double(), padding=1)
    if pos == 4:
        target -= skip
    gram, cross, energy = correlated(x, target)
    gram = (gram+gram.T)*.5
    source = grouped(layer.weight)
    original = source.double().flatten(1).numpy()
    alternatives = []
    rows = []
    for i, family in enumerate(FAMILIES):
        initial, steps = aligned(layer.weight, family, 63)
        codes, weights = [], []
        for j, candidate in enumerate(FAMILIES):
            if mode == "row" and j != i:
                codes.append(None)
                weights.append(None)
                continue
            seed = initial if i == j else nearest(source, steps.float(), candidate).int()
            z, report = causal(solver, original, "block", program, candidate, steps, seed,
                               gram, cross, 1)
            rows.append(report)
            codes.append(z)
            weights.append((z.double()*steps.double()).flatten(1).numpy())
        if mode == "row":
            codes[1-i] = torch.zeros_like(initial)
            weights[1-i] = weights[i]
        # A common base already exists for the anchor. Its greatest common
        # divisor may only reduce the multipliers. Keep it for each switch.
        ticks = (steps.double().numpy().reshape(64, 9)*2**24).astype(np.int64)
        mult = ticks//np.gcd.reduce(ticks, axis=1, keepdims=True)
        peak = [z.abs().numpy().reshape(64, 9, 64).max(axis=2) for z in codes]
        assert (peak[i]*mult <= 63).all()
        valid = peak[1-i]*mult <= 63
        options = best_switch(gram, cross, energy, weights[i], weights[1-i], valid,
                              verify=mode == "joint", local=mode == "descent")
        loss, switches = options[mode]
        tags = switches ^ bool(i)
        data = packet(tags, codes, steps)
        bank = decode(data, domain)
        z = torch.where(torch.from_numpy(tags[:, :, None, None]), codes[1], codes[0])
        assert torch.equal(bank, kernels(z*steps.float()))
        alternatives.append((loss, bank, data, options, tags))

    take = alternatives[1][0] < alternatives[0][0]
    bank = torch.where(torch.from_numpy(take[:, None, None, None]), alternatives[1][1],
                       alternatives[0][1])
    payload = [np.frombuffer(entry[2], np.uint8) for entry in alternatives]
    selected = np.concatenate((take.repeat(18), take.repeat(216)))
    data = np.where(selected, payload[1], payload[0]).tobytes()
    assert torch.equal(decode(data, domain), bank)
    assert byte_grid(bank, 63)[0] == 64
    tags = np.where(take[:, None], alternatives[1][4], alternatives[0][4])
    losses = {key:np.minimum(*(entry[3][key][0] for entry in alternatives))
              for key in alternatives[0][3]}
    if mode == "descent":
        assert np.all(losses["joint"] <= losses["descent"]+1e-10)
        assert np.all(losses["descent"] <= losses["row"]+1e-10)
    assert np.all(losses["joint"] <= losses["separate"]+1e-10)
    assert np.all(losses["separate"] <= losses["row"]+1e-10)
    value = F.conv2d(x.double(), bank.double(), padding=1)
    direct = (value-target).square().mean(dim=(0, 2, 3)).numpy()
    np.testing.assert_allclose(direct, losses[mode], atol=1e-9, rtol=1e-8)
    report = dict(after=float(direct.mean()), anchor_ball=int(take.sum()),
                  ball_taps=int(tags.sum()), mixed_rows=int((tags.any(1) & ~tags.all(1)).sum()),
                  costs={key:float(v.sum()) for key,v in losses.items()},
                  strict_vs_separate=int((losses["joint"] < losses["separate"]-1e-12).sum()),
                  sha256=hashlib.sha256(data).hexdigest(),
                  search_ns=sum(row["search_ns"] for row in rows),
                  total_ns=time.perf_counter_ns()-started)
    return bank, report, data
