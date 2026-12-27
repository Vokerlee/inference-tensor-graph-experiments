"""Cross-check exact tap packing and allocation independently of the models."""

from itertools import combinations

import numpy as np
import torch

from pbqp_budget_codec import BUDGET, GROUPS, HEADER, ROWS, TAPS, decode, encode
from pbqp_budget_search import COUNTS, MASKS, allocate
from pbqp_codecs import kernels
from pbqp_quartet_codec import alphabet


def check_stream():
    rng = np.random.default_rng(7451)
    original = alphabet("ball")[0]
    low = original[rng.integers(len(original), size=(ROWS, TAPS, 16))].reshape(ROWS, TAPS, 64)
    high = rng.integers(-8, 8, size=low.shape, dtype=np.int32)
    mult = rng.integers(1, 8, size=(ROWS, TAPS))
    base = np.exp2(-np.arange(ROWS, dtype=np.float64) % 17-24)
    for count in (BUDGET, 1, 0):
        mask = np.zeros(GROUPS, dtype=bool)
        mask[rng.choice(GROUPS, count, replace=False)] = True
        mask = mask.reshape(ROWS, TAPS)
        raw = encode(base, mult, mask, low, high)
        expected = np.where(mask[:, :, None], high, low)*(mult*base[:, None])[:, :, None]
        assert torch.equal(decode(raw), kernels(torch.from_numpy(expected).float()))

    for index, value in ((128, 0), (HEADER, 255), (-1, 1)):
        broken = bytearray(raw)
        broken[index] = value
        if index == HEADER:
            broken[index+1] = 255
        try:
            decode(broken)
        except ValueError:
            continue
        raise AssertionError("invalid packing accepted")


def check_selection():
    # Ten whole rows and two upgrades occupy exactly the budget. This
    # leaves only two optional positions on the last row, which has a
    # harmful pair of individually attractive changes.
    scores = np.zeros((ROWS, len(MASKS)))
    scores[:10] = -100*COUNTS
    scores[10:-1] = COUNTS
    scores[-1] = MASKS@np.array([-9, -8, -7, 1, 2, 3, 4, 5, 6])+10*MASKS[:, 0]*MASKS[:, 1]
    result = allocate(scores)
    assert result[:10].all() and not result[10:-1].any()
    assert result.sum() == BUDGET
    options = [(i, j) for i, j in combinations(range(TAPS), 2)]
    index = min(options, key=lambda pair:scores[-1, sum(1 << (8-i) for i in pair)])
    assert tuple(np.flatnonzero(result[-1])) == index == (0, 2)
    assert not allocate(np.broadcast_to(COUNTS, scores.shape)).any()


if __name__ == "__main__":
    check_stream()
    check_selection()
    print("Round trips, corrupt packets and exact budget cases passed.")
