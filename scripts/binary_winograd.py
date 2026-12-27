"""Binary endpoint-factored F(2,3) returns, one tile and output at a time."""

import numpy as np


M = 1 << 16
B = np.array([[1, 0, -1, 0], [0, 1, 1, 0], [0, -1, 1, 0], [0, 1, 0, -1]])
W = np.array([[1, 0, 0], [1, 1, 1], [1, -1, 1], [0, 0, 1]])
A = np.array([[2, 1, 1, 0], [0, 1, -1, -2]])
F = np.array([-1, 0, -1, -1])
CORNERS = ((0, 0), (0, 3), (3, 0), (3, 3))


def record(high):
    """High contributions to the inverse in a sum and two differences."""
    a = A[0]
    return int((a @ high @ a % 4) + 4 * (F @ high @ a % 2) + 8 * (a @ high @ F % 2))


def encode(products):
    """Use the spare sign positions when all four corners fit 15 bits."""
    words = products % M
    fields = record(products // M)
    for bit, index in enumerate(CORNERS):
        if not -16384 <= products[index] < 16384:
            raise ValueError("corner width exceeded")
        words[index] = (words[index] & 32767) | (((fields >> bit) & 1) << 15)
    return words.astype(np.uint16)


def decode(packet):
    words = packet.astype(np.int64)
    fields = 0
    for bit, index in enumerate(CORNERS):
        fields |= int(words[index] >> 15) << bit
        words[index] = ((words[index] + 16384) % 32768 - 16384) % M
    return reconstruct(words, fields)


def reconstruct(words, fields):
    numerator = A @ words @ A.T
    assert np.all(numerator % 4 == 0)
    beta, gamma = (fields >> 2) & 1, fields >> 3
    shift = (fields & 3) + 2 * np.array([[0, gamma], [beta, beta + gamma]])
    return (numerator // 4 + (M // 4) * shift + M // 2) % M - M // 2


def check_stream(terms):
    """Accumulate signed wraps, independently of high words of final products."""
    partial = np.zeros((4, 4), dtype=np.int64)
    state = np.zeros(3, dtype=np.int64)
    for term in terms:
        wraps, partial = np.divmod(partial + term, M)
        for i, j in np.argwhere(wraps != 0):
            state += wraps[i, j] * np.array([
                A[0, i] * A[0, j],
                F[i] * A[0, j],
                A[0, i] * F[j],
            ])
        state %= [4, 2, 2]
    products = terms.sum(axis=0)
    assert np.array_equal(partial, products % M)
    assert state @ [1, 4, 8] == record(products // M)

# The 0 edge updates alpha and its row/column bit. The 3 edge updates
# only the corresponding row/column bit. This order finalizes one field
# bit per edge pair after every interior term is available.
EDGE_PAIRS = (
    ((0, 1), (0, 2)),
    ((1, 0), (2, 0)),
    ((3, 1), (3, 2)),
    ((1, 3), (2, 3)),
)


def parity_encode(products):
    """Emit the second word of each pair as soon as its control bit is final."""
    words = products % M
    seen = np.zeros_like(products)
    seen[1:3, 1:3] = products[1:3, 1:3] // M
    for bit, (first, last) in enumerate(EDGE_PAIRS):
        assert words[first] % 2 == words[last] % 2
        seen[first] = products[first] // M
        seen[last] = products[last] // M
        control = (record(seen) >> bit) & 1
        words[last] = (words[last] & ~1) | control
    return words.astype(np.uint16)


def parity_decode(packet):
    words = packet.astype(np.int64)
    fields = 0
    for bit, (first, last) in enumerate(EDGE_PAIRS):
        fields |= int(words[last] & 1) << bit
        words[last] = (words[last] & ~1) | (words[first] & 1)
    return reconstruct(words, fields)
