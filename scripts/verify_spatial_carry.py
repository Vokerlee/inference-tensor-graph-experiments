"""Bound whole-image state for a two-part depthwise return and verify a replay."""

from collections import Counter
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np

import mobile_scale_input as source


def layers(fields):
    """Expose the reference inputs without propagating a quantized perturbation."""
    saved = source.convolution
    sites = []

    def observe(x, weights, stride=1):
        output = saved(x, weights, stride)
        if weights.shape[1:] == (1, 3, 3):
            name = next(k for k, v in fields.items() if weights is v)
            assert name.endswith(".conv_dw.weight")
            sites.append((name, x, weights, stride))
        return output

    source.convolution = observe
    try:
        head = source.prefix(fields)
    finally:
        source.convolution = saved
    assert len(sites) == 17 and head.shape == (49, 320)
    assert Counter(entry[-1] for entry in sites) == {1: 13, 2: 4}
    return sites


@lru_cache(maxsize=None)
def count_sums(taps, bits):
    """Bit j records whether j is an attainable shifted integer dot product."""
    mask = 1
    for tap in taps:
        for bit in range(bits):
            mask |= mask << (tap << bit)
    return mask.bit_count()


def sweep(size, stride, reverse):
    """Lengths of runs of equivalent active and first-use indices on one axis."""
    centers = list(range(0, size, stride))
    if reverse:
        centers.reverse()
    seen = set()
    runs = Counter()
    for center in centers:
        active = tuple(i for i in range(3) if 0 <= center + i - 1 < size)
        fresh = tuple(i for i in active if center + i - 1 not in seen)
        runs[active, fresh] += 1
        seen.update(center + i - 1 for i in active)
    return runs


def footprints(size, stride, reverse_rows=False, reverse_cols=False):
    # A site is new exactly when its row is new among previous output
    # rows and its column is new within the current output row.
    rows = sweep(size, stride, reverse_rows)
    cols = sweep(size, stride, reverse_cols)
    for (a, f), row_count in rows.items():
        for (b, g), col_count in cols.items():
            yield (tuple(3 * i + j for i in a for j in b),
                   tuple(3 * i + j for i in f for j in g), row_count * col_count)


def possibilities(row, indices, bits):
    taps = tuple(sorted(abs(int(row[j])) for j in indices if row[j]))
    return count_sums(taps, bits)


def image_floor(weights, size, stride, bits):
    """Lower bound by one realizable decision tree per channel, all digits free."""
    orders = [list(footprints(size, stride, *orientation))
              for orientation in product((False, True), repeat=2)]
    pixels = len(range(0, size, stride)) ** 2
    assert all(sum(count for _, _, count in order) == pixels for order in orders)
    total = 0
    for row in weights.reshape(-1, 9):
        best = 1
        for order in orders:
            leaves = 1
            for _, fresh, count in order:
                leaves *= possibilities(row, fresh, bits) ** count
            best = max(best, leaves)
        # Rounding down one log per channel keeps the joint lower bound valid.
        total += best.bit_length() - 1
    return max(0, total - 4 * pixels * len(weights))


def small_control():
    # A sliding width-two sum with two-bit entries and three overlapping windows.
    outputs = {tuple(x[i] + x[i + 1] for i in range(3))
               for x in product(range(4), repeat=4)}
    first = count_sums((1, 1), 2)
    following = count_sums((1,), 2)
    floor = first * following**2
    assert floor <= len(outputs) < first**3
    for size, stride in ((5, 1), (6, 2)):
        for rx, ry in product((False, True), repeat=2):
            expected = Counter()
            visited = set()
            for u in list(range(0, size, stride))[::(-1 if rx else 1)]:
                for v in list(range(0, size, stride))[::(-1 if ry else 1)]:
                    positions = [(i, (u + i // 3 - 1, v + i % 3 - 1)) for i in range(9)]
                    inside = [(i, p) for i, p in positions if min(p) >= 0 and max(p) < size]
                    expected[tuple(i for i, _ in inside),
                             tuple(i for i, p in inside if p not in visited)] += 1
                    visited.update(p for _, p in inside)
            assert expected == Counter({(a, b): n for a, b, n in footprints(size, stride, rx, ry)})
    return dict(real=len(outputs), lower=floor, independent=first**3)


def allocate(fields, side):
    bits = int(fields.sum()) * side
    return dict(bits=bits * side, aligned_bytes=((bits + 2047) // 2048) * 256 * side)


def codes(x, filters):
    assert x.min() >= 0 and x.max() <= 6
    inputs = np.rint(x * (255.0 / 6)).astype(np.int64)
    peak = np.max(abs(filters), axis=(1, 2, 3), keepdims=True)
    weights = np.rint(7 * filters / np.where(peak == 0, 1, peak)).astype(np.int64)
    assert abs(weights).max() <= 7
    return inputs, weights

def fields_for(span, peak):
    return np.array([int(peak * int(s) // 16).bit_length() for s in span], dtype=np.int64)


def layer(name, x, filters, stride):
    data, weights = codes(x, filters)
    size, _, channels = data.shape
    side = len(range(0, size, stride))
    outputs = side**2 * channels
    assert data.shape == (size, size, channels)
    assert size == stride * side
    # Charge all nine positions even at padded boundaries. Offsets thus need
    # no spatial lookup and the shift is a per-channel constant.
    span = np.abs(weights).sum(axis=(1, 2, 3))
    offset = np.minimum(weights, 0).sum(axis=(1, 2, 3))
    reference = source.convolution(data, weights, stride)
    assert int(np.abs(reference).max()) <= 255 * 9 * 7 < 2**15
    coarse, fine = np.divmod(data, 16)
    early = source.convolution(fine, weights, stride) - 15 * offset
    late = source.convolution(coarse, weights, stride)
    carry, first = np.divmod(early, 16)
    high = late + carry
    assert int(high.min()) >= -2048 and int(high.max()) < 2048
    restored = 16 * high + first + 15 * offset
    assert np.array_equal(restored, reference)

    finished, low = np.divmod(reference - 255 * offset, 16)
    assert np.array_equal(16 * finished + low + 255 * offset, reference)
    carry_width = fields_for(span, 15)
    full_width = fields_for(span, 255)
    assert np.all((0 <= carry) & (carry < (1 << carry_width)))
    assert np.all((0 <= finished) & (finished < (1 << full_width)))
    assert full_width.max() <= 12
    carry_cost = allocate(carry_width, side)
    retained = allocate(full_width, side)
    existing = allocate(np.full(channels, 4), size)
    if stride == 1:
        # Early message is now the raw low plane. The receiver has weights.
        assert fine.size == outputs
        reconstructed = source.convolution(fine, weights, stride) + 16 * late
        assert np.array_equal(reconstructed, reference)
    replay_floor = image_floor(weights, size, stride, 4)
    whole_floor = image_floor(weights, size, stride, 8)
    assert replay_floor <= carry_cost["bits"]
    assert whole_floor <= retained["bits"]
    if stride == 1:
        assert replay_floor == 0
    return dict(name=name, stride=stride, input_shape=data.shape, outputs=outputs,
                weight_digest=sha256(weights.astype("i1").tobytes()).hexdigest(),
                output_digest=sha256(reference.astype("<i2").tobytes()).hexdigest(),
                early_bits=4 * outputs, late_bits=12 * outputs, source_plane=existing,
                state_floor_bits=dict(with_replay=replay_floor, without_replay=whole_floor),
                carry=carry_cost, complete=retained,
                widths=dict(sorted(Counter(int(n) for n in carry_width).items())),
                omit_carry_wrong=int(np.count_nonzero(carry)),
                split_beats_floor=8 * carry_cost["aligned_bytes"] < whole_floor,
                replay_is_paid=existing["aligned_bytes"] + carry_cost["aligned_bytes"]
                > retained["aligned_bytes"])


def check():
    control = small_control()
    results = [layer(*site) for site in layers(source.parameters())]
    assert sum(x["omit_carry_wrong"] for x in results) > 0
    down = [row for row in results if row["stride"] == 2]
    predictions = dict(positive_replay_floor=sum(x["state_floor_bits"]["with_replay"] > 0 for x in down),
                       beats_no_replay=sum(x["split_beats_floor"] for x in down),
                       loses_if_charged=sum(x["replay_is_paid"] for x in down))
    return dict(checkpoint=source.MODEL_DIGEST, image=source.IMAGE_BLOB,
                control=control, reductions=predictions, layers=results)


if __name__ == "__main__":
    assert __debug__
    Path("spatial-carry.json").write_text(json.dumps(check(), indent=2) + "\n")
