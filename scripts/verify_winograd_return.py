"""Cross-check packed, streaming, odd-modulus and direct integer convolution."""

from itertools import product

import numpy as np

from binary_winograd import A, B, CORNERS, M, W, check_stream, decode, encode, record
from binary_winograd import parity_decode, parity_encode


def odd_inverse(left, right):
    modulus = M - 1
    half = pow(2, -1, modulus)
    inverse = (A * half) % modulus
    residues = ((left % modulus) * (right % modulus)).sum(axis=0) % modulus
    result = ((inverse @ residues) % modulus) @ inverse.T
    return (result + modulus // 2) % modulus - modulus // 2


def direct(data, kernel):
    return np.array([[(data[:, i:i+3, j:j+3] * kernel).sum() for j in range(2)]
                     for i in range(2)])


def verify(data, kernel, *, stream):
    left = B @ data @ B.T
    right = W @ kernel @ W.T
    expected = direct(data, kernel)
    assert np.abs(expected).max() < M // 2
    terms = left * right
    products = terms.sum(axis=0)
    packet = encode(products)
    assert np.array_equal(expected, decode(packet))
    assert np.array_equal(expected, parity_decode(parity_encode(products)))
    assert np.array_equal(expected, odd_inverse(left, right))
    if stream:
        check_stream(terms)
    # Mutate each control bit in isolation. All should affect the output.
    for index in CORNERS:
        packet[index] ^= 32768
        assert np.any(decode(packet) != expected)
        packet[index] ^= 32768
    return products, expected


def isolate(i, j, magnitude):
    """Build spatial factors, using at most 64 channels of signed four-bit data."""
    data = np.zeros((64, 4, 4), dtype=np.int64)
    kernel = np.zeros((64, 3, 3), dtype=np.int64)
    patterns = np.array([[1, -1, -1, -1], [1, 1, 1, 1],
                         [1, -1, 1, -1], [-1, -1, -1, 1]])
    x = np.outer(patterns[i], patterns[j])
    # Free taps are those with nonzero weight at the requested coordinate.
    ex = [np.array([1, -1, 0]), None, None, np.array([0, -1, 1])]
    basis = []
    for axis in (i, j):
        if ex[axis] is None:
            basis.append(np.diag(W[axis]))
        else:
            basis.append(ex[axis][None, :])
    taps = [np.outer(r, c) for r, c in product(*basis)]
    sign = np.sign(magnitude) * (-1)**((i == 3) + (j == 3))
    assert magnitude % 4 == 0
    rest = abs(magnitude) // 4
    channel = 0
    while rest:
        step = min(7, rest // (7 * len(taps))) or 1
        data[channel] = step * x
        for tap in taps:
            value = min(7, rest // step)
            kernel[channel] += sign * value * tap
            rest -= value * step
        channel += 1
    assert np.abs(kernel).max() <= 7
    return data, kernel


def finite_checks():
    directions = set()
    outcomes = set()
    prefix_pairs = 0
    cohort = []
    for i, j in product(range(4), repeat=2):
        middle = int(i in (1, 2)) + int(j in (1, 2))
        bits, value = [(14, 8192), (16, 32768), (17, 65536)][middle]
        pair = []
        for sign in (-1, 1):
            data, kernel = isolate(i, j, sign * value)
            p, y = verify(data, kernel, stream=True)
            assert np.count_nonzero(p) == 1 and p[i, j] == sign * value
            pair.append((p, y))
            if middle == 2:
                assert not (p % M).any()
                outcomes.add(tuple(y.flat))
                directions.add(record(p // M))
                cohort.append((data, kernel))
        assert np.array_equal(pair[0][0] % 2**bits, pair[1][0] % 2**bits)
        assert np.any(pair[0][1] != pair[1][1])
        prefix_pairs += 1
    zero = np.zeros_like(cohort[0][0])
    _, y = verify(zero, np.zeros_like(cohort[0][1]), stream=True)
    outcomes.add(tuple(y.flat))
    directions.add(0)
    assert len(outcomes) == len(directions) == 9
    # Check all combinations of high parts on unrestricted product tiles.
    # This is an inverse test only, without the four-bit spatial restriction.
    fields = set()
    for multiples in product(range(4), repeat=4):
        p = np.zeros((4, 4), dtype=np.int64)
        p[1:3, 1:3] = M * np.array(multiples).reshape(2, 2)
        fields.add(record(p // M))
        reference = (A @ p @ A.T // 4 + M // 2) % M - M // 2
        assert np.array_equal(reference, decode(encode(p)))
        assert np.array_equal(reference, parity_decode(parity_encode(p)))
    assert fields == set(range(16))

    rng = np.random.default_rng(20261227)
    for k in range(512):
        data = rng.integers(-7, 8, size=(64, 4, 4))
        kernel = rng.integers(-7, 8, size=(64, 3, 3))
        verify(data, kernel, stream=k < 16)
    return dict(matches=2 * prefix_pairs + 1 + 512, sign_pairs=prefix_pairs,
                indistinguishable_raw_outputs=len(outcomes), finite_fields=sorted(directions),
                unrestricted_patterns=256, unrestricted_fields=len(fields),
                rejected_mutations=4 * (2 * prefix_pairs + 1 + 512))
