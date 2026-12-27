"""Spend a fixed amount of decoder metadata on data-dependent four-bit taps."""

from itertools import product
import time

import numpy as np
import torch
import torch.nn.functional as F

from pbqp_budget_codec import BUDGET, ROWS, TAPS, decode, encode
from pbqp_codecs import activation, grouped, kernels
from pbqp_correlations import correlated
from pbqp_feedback import causal
from pbqp_lattice import aligned, byte_grid


MASKS = np.array(list(product((0, 1), repeat=TAPS)), dtype=np.float64)
COUNTS = MASKS.sum(axis=1).astype(int)


def upgrade_candidates(gram, field, original, cold, base):
    """Offer one dense alternative per tap while holding all other taps fixed."""
    gram = gram.reshape(TAPS, 64, TAPS, 64)
    same = np.stack([gram[i, :, i, :] for i in range(TAPS)])
    step = base[:, None, None, None]*np.arange(1, 8)[None, None, :, None]
    code = np.clip(np.rint(original[:, :, None, :]/step), -8, 7)
    delta = code*step-cold[:, :, None, :]
    # field is half the derivative of the complete row at its initial code.
    residual = field[:, :, None, :]+np.einsum("rtma,tab->rtmb", delta, same)
    weights = code*step
    for order in (range(64), reversed(range(64))):
        for j in order:
            diagonal = same[:, j, j]
            active = diagonal > 0
            safe = np.where(active, diagonal, 1.)
            ideal = weights[..., j]-residual[..., j]/safe[None, :, None]
            proposal = np.clip(np.rint(ideal/step[..., 0]), -8, 7)
            proposal = np.where(active[None, :, None], proposal, code[..., j])
            change = (proposal-code[..., j])*step[..., 0]
            residual += change[..., None]*same[None, :, j, None, :]
            weights[..., j] = proposal*step[..., 0]
            code[..., j] = proposal
    cost = ((weights-cold[:, :, None, :])*(field[:, :, None, :]+residual)).sum(3)
    best = cost.argmin(axis=2)
    wide = code[np.arange(ROWS)[:, None], np.arange(TAPS), best].astype(np.int32)
    return wide, best+1


def choose(unary):
    """Minimize the additive prediction with the same cap and no forced upgrades."""
    order = np.argsort(unary.ravel(), kind="stable")[:BUDGET]
    hot = np.zeros(unary.size, dtype=bool)
    hot[order] = unary.ravel()[order] < 0
    return hot.reshape(unary.shape)


def sequential(single, pair):
    """Update all remaining marginal costs after each accepted change."""
    gain = single.copy()
    selected = np.zeros_like(gain, dtype=bool)
    for _ in range(BUDGET):
        row, tap = np.unravel_index(gain.argmin(), gain.shape)
        if gain[row, tap] >= 0:
            break
        selected[row, tap] = True
        gain[row] += pair[row, :, tap]+pair[row, tap, :]
        gain[row, tap] = np.inf
    return selected


def guarded(single, scores):
    """Retain the additive row, its best single change or the anchor."""
    proposal = choose(single)
    rows = np.arange(ROWS)
    codes = 1 << np.arange(TAPS-1, -1, -1)
    unions = proposal.astype(int)@codes
    # A row with no initial upgrade has no space for a singleton.
    best = np.where(unions != 0, codes[single.argmin(axis=1)], 0)
    options = np.stack((np.zeros(ROWS, int), best, unions), axis=1)
    trial = np.take_along_axis(scores, options, axis=1)
    return MASKS[options[rows, trial.argmin(axis=1)]].astype(bool)


def allocate(scores):
    """Eliminate rows by exact cost at each possible number of four-bit taps."""
    candidates = []
    for k in range(TAPS+1):
        ids = np.flatnonzero(COUNTS == k)
        candidates.append(ids[scores[:, ids].argmin(axis=1)])
    options = np.stack(candidates, axis=1)
    values = np.take_along_axis(scores, options, axis=1)
    # best[b] is the minimum over the processed rows with at most b upgrades.
    best = np.zeros(BUDGET+1)
    back = []
    for costs in values:
        table = np.full((TAPS+1, BUDGET+1), np.inf)
        for k, cost in enumerate(costs):
            table[k, k:] = best[:BUDGET+1-k]+cost
        back.append(table.argmin(axis=0))
        best = table.min(axis=0)
    remaining = BUDGET
    indices = []
    for j in reversed(range(ROWS)):
        take = back[j][remaining]
        indices.append(options[j, take])
        remaining -= take
    selected = MASKS[indices[::-1]].astype(bool)
    assert selected.sum() == BUDGET-remaining
    # A second recurrence proceeds in reverse row order with exact cardinalities.
    check = np.full(BUDGET+1, np.inf)
    check[0] = 0
    for costs in values[::-1]:
        check = np.minimum.reduce([np.r_[np.full(k, np.inf), check[:BUDGET+1-k]+v]
                                   for k,v in enumerate(costs)])
    np.testing.assert_allclose(best, np.minimum.accumulate(check), rtol=1e-10, atol=1e-12)
    return selected


def optimize(gram, field, delta, original, cold):
    # All row costs have the same baseline. The objective contains only
    # the change produced by upgrading a subset of the nine taps.
    h = gram.reshape(TAPS, 64, TAPS, 64)
    pair = np.einsum("ria,iajb,rjb->rij", delta, h, delta, optimize=True)
    linear = 2*(delta*field).sum(axis=2)
    scores = (linear@MASKS.T+
              np.einsum("ki,rij,kj->rk", MASKS, pair, MASKS, optimize=True))
    single = linear+np.diagonal(pair, axis1=1, axis2=2)
    naive = (delta*(2*(cold-original)+delta)).sum(axis=2)
    plans = {"weight":choose(naive), "additive":choose(single),
             "guarded":guarded(single, scores), "greedy":sequential(single, pair),
             "joint":allocate(scores)}
    losses = {}
    for key, mask in plans.items():
        assert mask.sum() <= BUDGET
        ids = mask.astype(int)@(1 << np.arange(TAPS-1, -1, -1))
        losses[key] = float(scores[np.arange(ROWS), ids].sum())
        change = (delta*mask[:, :, None]).reshape(ROWS, -1)
        direct = ((2*field.reshape(ROWS, -1)+change@gram)*change).sum()
        np.testing.assert_allclose(losses[key], direct, rtol=1e-9, atol=1e-11)
    assert losses["greedy"] <= 1e-11
    assert losses["guarded"] <= min(0., losses["additive"])+1e-11
    assert losses["joint"] <= min(0., *losses.values())+1e-11
    return plans, losses


def fit_budget(mode, program, layer, dense, current, skip, pos, domain, sweeps, solver, *, observe=None):
    assert domain == "budget" and sweeps == 1
    started = time.perf_counter_ns()
    x = activation(current, pos != 0)
    target = F.conv2d(dense.double(), layer.weight.double(), padding=1)
    if pos == 4:
        target -= skip
    gram, cross, energy = correlated(x, target)
    gram = (gram+gram.T)*.5
    original = grouped(layer.weight).double().flatten(1).numpy()
    initial, steps = aligned(layer.weight, "ball", 63)
    z, report = causal(solver, original, "block", program, "ball", steps, initial,
                       gram, cross, 1)
    # Dividing by the row gcd preserves all tap steps. All multipliers are
    # at most seven because the incoming grid already has this property.
    ticks = (steps.double().numpy().reshape(ROWS, TAPS)*2**24).astype(np.int64)
    common = np.gcd.reduce(ticks, axis=1)
    base = common.astype(np.float64)*2**-24
    mult = ticks//common[:, None]
    assert np.all((mult >= 1) & (mult <= 7))
    code = z.numpy().reshape(ROWS, TAPS, 64)
    cold = code*(base[:, None]*mult)[:, :, None]
    field = cold.reshape(ROWS, -1)@gram-cross
    before = ((field-cross)*cold.reshape(ROWS, -1)).sum(axis=1)+energy
    source = original.reshape(cold.shape)
    field = field.reshape(cold.shape)
    start = time.perf_counter_ns()
    wide, factor = upgrade_candidates(gram, field, source, cold, base)
    delta = wide*(base[:, None]*factor)[:, :, None]-cold
    preparation = time.perf_counter_ns()-start
    start = time.perf_counter_ns()
    plans, losses = optimize(gram, field, delta, source, cold)
    elapsed = time.perf_counter_ns()-start
    hot = plans[mode]
    if observe is not None:
        observe(program, gram, cross, original, initial, steps, cold, field, delta, hot)
    data = encode(base, np.where(hot, factor, mult), hot, code, wide)
    bank = decode(data)
    expected = kernels(torch.from_numpy(cold+hot[:, :, None]*delta).float())
    assert torch.equal(expected, bank) and byte_grid(bank, 63)[0] == ROWS
    value = F.conv2d(x.double(), bank.double(), padding=1)
    after = float((value-target).square().mean())
    np.testing.assert_allclose(after, (before.sum()+losses[mode])/ROWS, atol=1e-9, rtol=1e-8)
    report.update(before=float(before.mean()), after=after, extra_costs=losses,
                  upgrades=int(hot.sum()), changed=int((plans["joint"] != plans["additive"]).sum()),
                  vs_greedy=int((plans["joint"] != plans["greedy"]).sum()),
                  counts=np.bincount(hot.sum(1), minlength=10).tolist(),
                  offsets=hot.sum(0).tolist(), preparation_ns=preparation, planning_ns=elapsed,
                  total_ns=time.perf_counter_ns()-started)
    return bank, report, data
