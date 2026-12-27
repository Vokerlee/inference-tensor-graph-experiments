"""Equal-size W3 and two-of-four W4 convolution filter streams.

Each tap/output pair has a binary16 scale and 16 consecutive 12-bit
little-endian words. Zero-valued retained entries still occupy a slot.
These are storage formats, not instructions or device timing models.
"""

import numpy as np
import torch

from pbqp_prune import DROP


def activation(x, unsigned):
    limit = 255 if unsigned else 127
    peak = x.abs().amax(dim=(1, 2, 3), keepdim=True)
    step = torch.where(peak == 0, 1, peak/limit)
    if unsigned:
        assert x.min() >= 0
    return (x/step).round().clamp(0 if unsigned else -limit, limit)*step


def grouped(w):
    return w.permute(0, 2, 3, 1).contiguous().view(64, 9, 16, 4)


def kernels(w):
    return w.reshape(64, 3, 3, 64).permute(0, 3, 1, 2).contiguous()


def quantize(w, bits):
    limit = (1 << (bits-1))-1
    peak = grouped(w).abs().amax(dim=(2, 3), keepdim=True)
    scale = (peak/limit).half().clamp_min(2**-24)
    assert torch.isfinite(scale).all()
    code = (grouped(w)/scale.float()).round().clamp(-limit, limit).to(torch.int16)
    return code, scale


def support(labels):
    ids = np.array([list(map(int, row)) for row in labels]).reshape(64, 9, 16)
    return torch.from_numpy(DROP[ids] == 0)


def pack(code, scale, keep):
    if keep is None:
        assert int(code.abs().max()) <= 3
        word = sum((code[..., i] & 7) << (3*i) for i in range(4))
    else:
        assert int(code.abs().max()) <= 7
        assert (keep.sum(dim=-1) == 2).all()
        lo, hi = keep.nonzero()[:, -1].short().reshape(64, 9, 16, 2).unbind(-1)
        a, b = code[keep].reshape(64, 9, 16, 2).unbind(-1)
        word = (a & 15) | ((b & 15) << 4) | (lo << 8) | (hi << 10)
    p, q = word[..., ::2], word[..., 1::2]
    packed = torch.stack((p, (p >> 8) | (q << 4), q >> 4), dim=-1).byte()
    return scale.numpy().astype("<f2").tobytes()+packed.numpy().tobytes()


def unpack(data, sparse):
    assert len(data) == 14976
    n = 64*9
    scale = np.frombuffer(data, dtype="<f2", count=n).astype(np.float32)
    arr = np.frombuffer(data, dtype=np.uint8, offset=n*2).astype(np.int32)
    a, b, c = arr.reshape(-1, 3).T
    pair = np.stack((a | ((b & 15) << 8), (b >> 4) | (c << 4)), axis=1).ravel()
    if sparse:
        lo, hi = (pair >> 8) & 3, pair >> 10
        assert np.all(lo < hi)
        code = np.zeros((len(pair), 4), np.int32)
        row = np.arange(len(pair))
        code[row, lo] = ((pair+8) & 15)-8
        code[row, hi] = (((pair >> 4)+8) & 15)-8
    else:
        code = (((pair[:, None] >> (3*np.arange(4)))+4) & 7)-4
    result = code.reshape(n, 64).astype(np.float32)*scale[:, None]
    return kernels(torch.from_numpy(result))
