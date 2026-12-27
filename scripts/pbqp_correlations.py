"""Gram matrix of a 3x3 convolution from relative offsets and exact border terms."""

from itertools import product

import torch
from torch.nn.functional import pad


TAPS = tuple(product(range(-1, 2), repeat=2))


def shifted(a, b, delta):
    """Two columns of zeros prevent row wrap. Two rows separate images."""
    if delta < 0:
        return shifted(b, a, -delta).T
    if not delta:
        return a.T@b
    return a[:-delta].T@b[delta:]


def rim(values):
    # For equal vertical offsets only the first or last image row
    # can be missing. Analogously for columns after transposing H,W.
    terms = {}
    for offset, index in ((1, 0), (-1, -1)):
        line = values[:, index]
        for gap in (0, 1, 2):
            left = line if gap == 0 else line[:, :-gap]
            right = line[:, gap:]
            terms[offset, gap] = left.flatten(0, 1).T@right.flatten(0, 1)
    return terms


def correlated(x, target, correct=True):
    """Return the same three averages as explicit zero-padded patches."""
    n, c, h, w = x.shape
    if h < 3 or w < 3 or target.shape != x.shape or x.device.type != "cpu":
        raise ValueError("expected equal CPU tensors with spatial dimensions at least three")
    count = n*h*w
    a = x.permute(0, 2, 3, 1).double().contiguous()
    t = target.permute(0, 2, 3, 1).double().contiguous()
    pitch = w+2
    flat = pad(a, (0, 0, 0, 2, 0, 2)).reshape(-1, c)
    out = pad(t, (0, 0, 0, 2, 0, 2)).reshape(-1, c)
    rhs = torch.cat([shifted(out, flat, y*pitch+z) for y, z in TAPS], dim=1)
    energy = t.square().sum(dim=(0, 1, 2))
    rows, cols = (rim(a), rim(a.transpose(1, 2))) if correct else ({}, {})
    blocks = torch.empty(9, c, 9, c, dtype=torch.float64)
    shared = {}
    for i, (y, z) in enumerate(TAPS):
        for j in range(i, 9):
            dy, dx = TAPS[j][0]-y, TAPS[j][1]-z
            if (dy, dx) not in shared:
                shared[dy, dx] = shifted(flat, flat, dy*pitch+dx)
            block = shared[dy, dx]
            if correct:
                if dy == 0 and y:
                    block = block-rows[y, dx]
                if dx == 0 and z:
                    block = block-cols[z, dy]
                if i == j and y and z:
                    corner = a[:, 0 if y == 1 else -1, 0 if z == 1 else -1]
                    block = block+corner.T@corner
            blocks[i, :, j] = block
            if i != j:
                blocks[j, :, i] = block.T
    assert len(shared) == 13
    gram = blocks.reshape(9*c, 9*c)
    return tuple((v/count).numpy() for v in (gram, rhs, energy))


def batched(x, target):
    """Materialize one NHWC patch tensor, including all images in the product."""
    n, c, h, w = x.shape
    count = n*h*w
    image = x.permute(0, 2, 3, 1).double().contiguous()
    padded = pad(image, (0, 0, 1, 1, 1, 1))
    windows = padded.unfold(1, 3, 1).unfold(2, 3, 1)
    matrix = windows.permute(0, 1, 2, 4, 5, 3).reshape(count, 9*c)
    t = target.permute(0, 2, 3, 1).double().reshape(count, c).contiguous()
    return tuple((v/count).numpy() for v in (matrix.T@matrix, t.T@matrix, t.square().sum(0)))
