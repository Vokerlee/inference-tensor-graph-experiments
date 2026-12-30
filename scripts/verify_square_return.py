"""Audit one-word Winograd returns against raw, signed and residue controls."""

from functools import cache
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from verify_dense_operands import MODEL, REVISION, TRANSFER, URL, coded_layers

SOURCE = Path("reports/statistics/2026-12-27-dense-operands/dense-operands.json")
INPUT = np.array([[1, 0, -1, 0], [0, 1, 1, 0], [0, -1, 1, 0], [0, 1, 0, -1]])
WEIGHT = np.array([[1, 0, 0], [1, 1, 1], [1, -1, 1], [0, 0, 1]])
OUTPUT = np.array([[2, 1, 1, 0], [0, 1, -1, -2]])
WORD = 2**32
MOD = 98303
STRIDE = 43520
RADII = np.array([32768, 38912, 45056, 49152, 57344, 65536])
UNEQUAL = ((5, 0), (6, 3), (9, 12), (10, 15))
OPPOSITE = ((1, 2), (13, 14), (4, 8), (7, 11))
MODES = ("halves", "shift", "residue16", "interval", "adaptive")


def signed(value, modulus):
    return (value + modulus // 2) % modulus - modulus // 2


def transform(weights):
    # Axes are transform point, output column and input lane.
    panels = WEIGHT @ weights @ WEIGHT.T
    assert np.abs(panels).max() <= 63
    return panels.reshape(128, 128, 16).transpose(2, 0, 1)


def correlate(tiles, weights):
    windows = np.lib.stride_tricks.sliding_window_view(tiles, (3, 3), axis=(-2, -1))
    return np.einsum("bcijhw,ochw->boij", windows, weights, optimize=True)


def dots(tiles, panels):
    fields = INPUT @ tiles @ INPUT.T
    assert np.abs(fields).max() <= 127
    return np.einsum("bci,ioc->ibo", fields.reshape(-1, 128, 16), panels, optimize=True)


def inverse(recovered, modulus=None):
    panels = recovered.transpose(1, 2, 0).reshape(*recovered.shape[1:], 4, 4)
    numerator = OUTPUT @ panels @ OUTPUT.T
    if modulus is None:
        assert not np.any(numerator % 4)
        return numerator // 4
    residue = numerator % modulus
    if np.ndim(modulus):
        # Any odd column modulus is its own inverse modulo four.
        multiple = (-residue * modulus) % 4
    else:
        multiple = residue % 4
    exact = residue + multiple * modulus
    assert not np.any(exact % 4)
    return signed(exact // 4, modulus)


def full_range(values, radii):
    recovered = np.empty_like(values)
    for i, j in UNEQUAL:
        x, y = values[i], values[j]
        code = STRIDE * (x % MOD) + 21504
        quotient, remainder = np.divmod((code + y) % WORD, STRIDE)
        recovered[i], recovered[j] = quotient, remainder - 21504

    modes = []
    for i, j in OPPOSITE:
        x, y = values[i], values[j]
        assert not np.any((x - y) % 2)
        assert np.all(radii[i] + radii[j] <= 86016)
        mode = np.searchsorted(RADII, radii[j], side="right")
        base = RADII[mode]
        assert np.all(base * (radii[i] + 1) < 2**31)
        code = 2 * base * (x // 2)
        word = signed((code % WORD + y) % WORD, WORD)
        quotient, remainder = np.divmod(word + base, 2 * base)
        recovered[j] = remainder - base
        recovered[i] = 2 * quotient + recovered[j] % 2
        modes.append(mode)

    assert not np.any((recovered - values) % MOD)
    return inverse(recovered, MOD), np.bincount(np.concatenate(modes), minlength=6)


def pairs(mask):
    """Cover every point once, retaining a common orientation on all columns."""
    @cache
    def solve(left):
        if not left:
            return ()
        i = (left & -left).bit_length() - 1
        tail = left ^ (1 << i)
        for j in range(i + 1, 16):
            if not (tail >> j & 1):
                continue
            if mask[i, j] or mask[j, i]:
                rest = solve(tail ^ (1 << j))
                if rest is not None:
                    pair = (i, j) if mask[i, j] else (j, i)
                    return (pair,) + rest
        return None

    return solve((1 << 16) - 1)


def compatibility(mode, radius, spatial):
    widths = np.array([1 + int(row.max()).bit_length() for row in radius])
    fits = widths <= 16
    if mode == "halves":
        return fits[:, None] & fits[None, :]
    if mode == "shift":
        return widths[:, None] + widths[None, :] <= 32
    if mode == "residue16":
        return np.broadcast_to(fits & (spatial.max() <= 32767), (16, 16))
    length = 2 * radius + 1
    prefix = length if mode == "interval" else np.minimum(length, 2 * spatial + 1)
    return (prefix[:, None, :] * length[None, :, :] <= WORD).all(axis=2)


def limit(mode, rates, direct):
    def mask_at(peak):
        return compatibility(mode, peak * rates, peak * direct)

    low, high = 0, 32
    while low + 1 < high:
        mid = (low + high) // 2
        if pairs(mask_at(mid)) is None:
            high = mid
        else:
            low = mid
    witnesses = None
    if high <= 31:
        # Bit j records the option of sending j second on a row-i prefix.
        failed = mask_at(high).copy()
        np.fill_diagonal(failed, False)
        witnesses = [sum(1 << int(j) for j in np.flatnonzero(row)) for row in failed]
    return dict(peak=low, pairs=pairs(mask_at(low)), next_masks=witnesses)

def replay(mode, plan, values, radius, spatial):
    """Apply the midpoint code and the endpoint reader on the actual dots."""
    recovered = np.empty_like(values)
    mod = 2 * spatial + 1
    control = []
    for i, j in plan:
        x, y = values[i], values[j]
        if mode in ("halves", "shift", "residue16"):
            shift = 16 if mode != "shift" else 1 + int(radius[j].max()).bit_length()
            control.append(shift)
            prefix = x % 65535 if mode == "residue16" else x
            word = ((prefix << shift) + y) % WORD
            suffix = signed(word, 1 << shift)
            high = ((word - suffix) % WORD) >> shift
            recovered[i] = high if mode == "residue16" else signed(high, 1 << (32 - shift))
            recovered[j] = suffix
        else:
            width = 2 * radius[j] + 1
            reduce = (mode == "adaptive") & (radius[i] > spatial)
            prefix = np.where(reduce, x % mod, x + radius[i])
            word = (prefix * width + radius[j] + y) % WORD
            high, low = np.divmod(word, width)
            recovered[i] = np.where(reduce, high, high - radius[i])
            recovered[j] = low - radius[j]
    if mode == "residue16":
        assert not np.any((values - recovered) % 65535)
        result = inverse(recovered, 65535)
    elif mode == "adaptive":
        assert not np.any((values - recovered) % mod)
        result = inverse(recovered, mod[None, :, None, None])
    else:
        assert np.array_equal(recovered, values)
        result = inverse(recovered)
    return result, control


def probes(peak, weights):
    rng = np.random.default_rng(20261230)
    ones = np.ones((128, 4, 4), dtype=np.int64)
    almost_zero = np.zeros_like(ones)
    almost_zero[0, 0, 1] = 1
    extreme = np.zeros_like(ones)
    extreme[:, :3, :3] = np.sign(weights[0]) * peak
    noise = rng.integers(-peak, peak + 1, size=(5, 128, 4, 4))
    return np.stack((ones * peak, -ones * peak, almost_zero, extreme, -extreme, *noise))


def exercise(weights):
    panels = transform(weights)
    rates = 4 * np.abs(panels).sum(axis=2)
    direct = np.abs(weights).sum(axis=(1, 2, 3))
    plans = {mode: limit(mode, rates, direct) for mode in MODES}
    for peak in sorted({6, *(plan["peak"] for plan in plans.values())} - {0}):
        tiles = probes(peak, weights)
        values = dots(tiles, panels)
        reference = correlate(tiles, weights)
        assert np.array_equal(inverse(values), reference)
        if peak == 6:
            full, histogram = full_range(values, 6 * rates)
            assert np.array_equal(reference, full)
        for mode, plan in plans.items():
            if plan["peak"] != peak:
                continue
            result, control = replay(mode, plan["pairs"], values, peak * rates, peak * direct)
            assert np.array_equal(result, reference)
            plan["checked_outputs"] = result.size
            if control:
                plan["suffix_bits"] = control
    return dict(max_spatial_rate=int(direct.max()), max_rates=rates.max(axis=1).tolist(),
                modes_at_six=histogram.tolist(), full_outputs=full.size, rules=plans)


def stress():
    weights = np.full((128, 128, 3, 3), 7, dtype=np.int64)
    # Force every mixed suffix mode in a different column by scaling its line norm.
    for index, count in enumerate([20, 67, 82, 91, 100, 124]):
        weights[index, count:] = 0
        weights[index, :count] = 7 * np.outer([1, -1, 1], [1, -1, 1])
    weights[6] = 0
    weights[6, 0, 0, 0] = 1
    result = exercise(weights)
    assert min(result["modes_at_six"]) > 0
    panels = transform(weights)
    tiles = probes(6, weights)
    values = dots(tiles, panels)
    assert values[5, 0, -1] == 193536
    assert correlate(tiles, weights)[0, -1, 0, 0] == 48384
    lost = int(np.sum(values[1, :, :] % 2 != 0))
    assert lost > 0
    wrapped = signed(values, 65536)
    assert not np.array_equal(wrapped, values)
    result["wrong_parity_dots"] = lost
    result["raw16_wrapped_dots"] = int(np.count_nonzero(wrapped - values))
    return result


def main():
    source = json.loads(SOURCE.read_text())
    transfer = f"https://huggingface.co/{MODEL}/resolve/{TRANSFER}/vae/diffusion_pytorch_model.safetensors"
    result = dict(stress=stress(), banks=[])
    for cohort, url, revision in (("development", URL, REVISION), ("transfer", transfer, TRANSFER)):
        frozen = source[cohort]
        assert frozen["revision"] == revision
        for layer, _, _, codes, _ in coded_layers(url, frozen):
            digest = sha256(codes.astype("i1").tobytes()).hexdigest()
            assert digest == frozen["layers"][layer]["codes"]
            record = dict(cohort=cohort, layer=layer, codes=digest, **exercise(codes))
            result["banks"].append(record)
            print(cohort, layer, [record["rules"][mode]["peak"] for mode in MODES], flush=True)
    assert len(result["banks"]) == 10
    Path("square-return.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
