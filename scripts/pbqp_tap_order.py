"""Rotate tap order at fixed activations and capture the deployed quadratic."""

from functools import partial
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from pbqp_budget_search import BUDGET, fit_budget, optimize, upgrade_candidates
from pbqp_decoder import CALIBRATION, inputs
from pbqp_feedback import causal
from pbqp_packet import load_packet, write_packet
from pbqp_packet_eval import calibrate
from pbqp_preview import architecture
from pbqp_quartet import search


def audit(rows, graph, program, gram, cross, original, initial, steps,
          anchor, field, delta, selected):
    # All orders see the same inputs and targets from the forward trajectory.
    # Position is the physical tap. Rank is its place in feedback order.
    ranks = []
    position = []
    start_loss = []
    final_loss = []
    different = []
    for shift in range(9):
        order = np.roll(np.arange(9), -shift)
        index = (order[:, None]*64+np.arange(64)).ravel()
        candidate, _ = causal(search, original[:, index], "block", program, "ball",
                              steps[:, order], initial[:, order], gram[np.ix_(index, index)],
                              cross[:, index], 1)
        code = candidate[:, np.argsort(order)]
        cold = (code.double()*steps.double()).reshape(64, 9, 64).numpy()
        ticks = np.rint(steps.double().numpy().reshape(64, 9)*2**24).astype(np.int64)
        base = np.gcd.reduce(ticks, axis=1)*2**-24
        derivative = cold.reshape(64, 576)@gram-cross
        source = original.reshape(cold.shape)
        change = (cold-anchor).reshape(64, 576)
        diff = float((change*(2*field.reshape(64, 576)+change@gram)).sum())
        start_loss.append(diff)
        wide, factor = upgrade_candidates(gram, derivative.reshape(cold.shape), source, cold, base)
        alternative = wide*(factor*base[:, None])[:, :, None]-cold
        masks, costs = optimize(gram, derivative.reshape(cold.shape), alternative, source, cold)
        hot = masks["joint"]
        if shift == 0:
            np.testing.assert_array_equal(anchor, cold)
            np.testing.assert_array_equal(delta, alternative)
            np.testing.assert_array_equal(selected, hot)
        different.append(int(np.count_nonzero(hot != selected)))
        final_loss.append(diff+costs["joint"])
        tags = hot.sum(0)
        position.append(tags.tolist())
        ranks.append(tags[order].tolist())
    rows.append(dict(by_position=position, by_rank=ranks, changed=different,
                     relative_before=start_loss, relative_after=final_loss))
    interaction = np.einsum("ria,iajb,rjb->rij", delta, gram.reshape(9,64,9,64),
                            delta, optimize=True)
    unary = 2*(delta*field).sum(axis=2)+np.diagonal(interaction, axis1=1, axis2=2)
    a, b = np.triu_indices(9, 1)
    pair = interaction[:, a, b]+interaction[:, b, a]
    # Original costs and masks, in row order. No weights or activations.
    graph.append(np.column_stack((unary, pair, selected.astype(np.float64))))


@torch.inference_mode()
def main(models, dest, name):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    dest.mkdir(exist_ok=True)
    arch = architecture(models, name)
    net = arch.TAESD(str(models/f"{name}_encoder.pth"), str(models/f"{name}_decoder.pth")).eval()
    z = net.encoder(inputs(models, CALIBRATION))
    rows, graph = [], []
    observe = partial(audit, rows, graph)
    method = partial(fit_budget, "joint", observe=observe)
    data, fit, expected = calibrate(net, z, arch.Block, "budget", 1, method)
    path = dest/"budget.bin"
    write_packet(path, name, "budget", net.decoder, arch.Block, data)
    assert torch.equal(load_packet(path, arch, name)(z), expected)
    matrices = np.stack(graph).astype("<f8")
    assert matrices.shape == (33, 64, 54) and np.isfinite(matrices).all()
    np.savez_compressed(dest/"objectives.npz", rows=matrices)
    result = dict(name=name, file_hash=hashlib.sha256(path.read_bytes()).hexdigest(),
                  shape=list(matrices.shape), cap=BUDGET, layers=rows,
                  objective_hash=hashlib.sha256(matrices.tobytes()).hexdigest(),
                  original_loss=[r["before"]*64 for r in fit])
    (dest/"order.json").write_text(json.dumps(result, allow_nan=False)+"\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
