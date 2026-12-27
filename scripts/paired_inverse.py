"""Streaming inverse of paired integer F(2,3) reductions."""

import numpy as np

from binary_winograd import A, B, M, W


def signed(x, modulus=M):
    return (x + modulus // 2) % modulus - modulus // 2


def butterflies(pair, modulus=M):
    """One local sum/difference with exact halving and output wrap at 2M."""
    x, y = pair % (4 * modulus)
    assert (x - y) % 2 == 0
    return np.array([x + y, x - y]) // 2 % (2 * modulus)


def recover(first, last, modulus=M):
    """First is low r. Last contains s without parity and with a folded carry."""
    second = 2 * last + (first & 1)
    return np.stack((first + second, first - second)) // 2 % modulus


def interior(rows, signed_first=None, modulus=M):
    """signed_first is a per-filter decoding choice, independent of the patch."""
    r, s = (butterflies(row, modulus) for row in rows)
    if signed_first is None:
        first = r % modulus
        last = (s >> 1) ^ ((r // modulus) * (modulus // 2))
        return recover(first, last, modulus)

    # No state crosses between the two rows. Each uses only the static mode.
    if signed_first:
        first = signed(r, modulus)
        last = s >> 1
        return recover(first, last, modulus)
    first = r >> 1
    last = signed(s, modulus)
    result = recover(last, first, modulus)
    result[1] = -result[1] % modulus
    return result


def spatial(products, signed_first=None):
    """Use only the two 18-bit partials of each issue."""
    tile = interior(products[1:3, 1:3], signed_first)
    for endpoint, out, sign in ((0, 0, 1), (3, 1, -1)):
        tile[out] += sign * butterflies(products[endpoint, 1:3])
        tile[:, out] += sign * butterflies(products[1:3, endpoint])
    corners = products[::3, ::3] % M
    tile += corners * np.array([[1, -1], [-1, 1]])
    return signed(tile)


def ordinary_eleven(data, kernel):
    """Return two shared vertical residuals and one common vertical pair."""
    x0, x1, x2, x3 = data.transpose(2, 0, 1)
    w0, w1, w2 = kernel.transpose(2, 0, 1)

    def vertical(left, right):
        d = np.vstack(left) @ B.T
        g = np.vstack(right) @ W.T
        assert np.abs(d).max() <= 127 and np.abs(g).max() <= 127
        totals = (d * g).sum(axis=0)
        return A @ totals // 2

    z = x1 + x2
    p, q, r = w1.T
    shared = q @ (z[:, 1] + z[:, 2])
    first = p @ z[:, 0] + (r - q) @ z[:, 2]
    last = (p - q) @ z[:, 1] + r @ z[:, 3]
    common = np.array([shared + first, shared + last])
    left = vertical((x0, x2), (w0, w2 - w1))
    right = vertical((x1, x3), (w0 - w1, w2))
    return np.stack((left + common, right + common), axis=1)


def row_limits(g, peak):
    """Exact bound for each of the two horizontally decoded middle rows."""
    weights = W @ g @ W.T
    mixed = weights[:, 1:3, 1:3]
    norms = np.abs(mixed).max(axis=2).sum(axis=0)
    return 2 * peak * norms


def witness(g, peak, i):
    """Extremize the first of the two half sums with independent spatial signs."""
    weights = W @ g @ W.T
    plus, minus = weights[:, i, 1:3].T
    middle = np.stack((plus - minus, plus + minus), axis=1) // 2
    data = np.zeros((g.shape[0], 4, 4), dtype=np.int64)
    data[:, :, 1:3] = peak * np.sign(middle)[:, None, :] * B[i, :, None]
    return data
