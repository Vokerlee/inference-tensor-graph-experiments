"""A fixed-size weight file for the 16-channel TAESD3 and TAEF1 decoders."""

import hashlib
from pathlib import Path
import struct

import numpy as np
import torch

from pbqp_codecs import activation
from pbqp_quartet_codec import decode


DOMAINS = ("dense", "sparse", "hybrid")
FILE_TAGS = DOMAINS+("pair12", "ball", "adaptive", "budget", "int4", "tap4")
MODELS = ("taesd3", "taef1")
MAGIC = b"PBQPD001"
HEADER = struct.Struct("<8sBBI18x32s")
FILTER = 14976
SIZE = HEADER.size + 33*FILTER + (16+3)*64*9*2 + (31*64+3)*4


def filter_bytes(domain):
    if domain == 'tap4':
        return 64*9*2+64*576//2
    return 64*2+64*576//2 if domain == "int4" else FILTER


def file_bytes(domain):
    return SIZE+33*(filter_bytes(domain)-FILTER)


class RoundedConv(torch.nn.Module):
    """Reference execution. This reader expands the filters into FP32."""

    def __init__(self, layer, unsigned):
        super().__init__()
        self.layer = layer
        self.unsigned = unsigned

    def forward(self, x):
        return self.layer(activation(x, self.unsigned))


def topology(decoder, block):
    """Yield the parent, position and input mode in serialization order."""
    for i, stage in enumerate(decoder):
        if isinstance(stage, block):
            if stage.pool is not None or not isinstance(stage.skip, torch.nn.Identity):
                raise ValueError("unsupported residual block")
            for pos in (0, 2, 4):
                yield stage.conv, pos, pos != 0
        elif isinstance(stage, torch.nn.Conv2d):
            internal = stage.in_channels == stage.out_channels == 64
            yield decoder, i, True if internal else None


def write_packet(path, model, domain, decoder, block, filters):
    payload = bytearray()
    iterator = iter(filters)
    for parent, key, mode in topology(decoder, block):
        layer = parent[key]
        if mode is None:
            payload.extend(layer.weight.detach().numpy().astype("<f2").tobytes())
        else:
            packet = next(iterator)
            if len(packet) != filter_bytes(domain):
                raise ValueError("unexpected layer length")
            payload.extend(packet)
        if layer.bias is not None:
            payload.extend(layer.bias.detach().numpy().astype("<f4").tobytes())
    if next(iterator, None) is not None or len(payload)+HEADER.size != file_bytes(domain):
        raise ValueError("wrong number of filters")
    prefix = HEADER.pack(MAGIC, MODELS.index(model), FILE_TAGS.index(domain), len(payload), b"")
    digest = hashlib.sha256(prefix[:32]+payload).digest()
    Path(path).write_bytes(prefix[:32]+digest+payload)


@torch.no_grad()
def load_packet(path, architecture, expected=None, factory=None):
    """Load from the file and architecture definitions, without a pretrained state."""
    raw = Path(path).read_bytes()
    if len(raw) < HEADER.size:
        raise ValueError("wrong decoder file length")
    magic, model, domain, size, digest = HEADER.unpack_from(raw)
    if magic != MAGIC or size+HEADER.size != len(raw) or model >= len(MODELS) or domain >= len(FILE_TAGS):
        raise ValueError("unknown decoder layout")
    if hashlib.sha256(raw[:32]+raw[HEADER.size:]).digest() != digest:
        raise ValueError("decoder checksum mismatch")
    if expected is not None and MODELS[model] != expected:
        raise ValueError("wrong checkpoint family")
    tag = FILE_TAGS[domain]
    if len(raw) != file_bytes(tag):
        raise ValueError("file length disagrees with decoder format")
    decoder = architecture.Decoder(latent_channels=16)
    cursor = HEADER.size

    def tensor(dest, dtype):
        nonlocal cursor
        view = np.frombuffer(raw, dtype=dtype, count=dest.numel(), offset=cursor)
        cursor += view.nbytes
        dest.copy_(torch.from_numpy(view.astype(np.float32)).view_as(dest))

    for parent, key, mode in topology(decoder, architecture.Block):
        layer = parent[key]
        if mode is None:
            tensor(layer.weight, "<f2")
        else:
            packet = raw[cursor:cursor+filter_bytes(tag)]
            cursor += filter_bytes(tag)
        if layer.bias is not None:
            tensor(layer.bias, "<f4")
        if mode is not None:
            if factory is None:
                if tag == "budget":
                    from pbqp_budget_codec import decode as decode_budget
                    layer.weight.copy_(decode_budget(packet))
                else:
                    layer.weight.copy_(decode(packet, tag))
                parent[key] = RoundedConv(layer, mode)
            else:
                parent[key] = factory(packet, tag, layer, mode)
    if cursor != len(raw):
        raise ValueError("unconsumed decoder bytes")
    return decoder.eval()
