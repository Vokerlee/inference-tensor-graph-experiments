"""Fetch only the frozen context parameters and retain an exact range receipt."""

import json
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from struct import iter_unpack, unpack
from urllib.request import Request, urlopen


REVISION = "3a3174c6ed09834f7957c1650aa441741bcc845a"
SOURCE = f"https://huggingface.co/timm/gcresnet50t.ra2_in1k/resolve/{REVISION}/model.safetensors"
PREFIX = "stages.0.0.attn."
SPECS = {
    "conv_attn.weight": [1, 64, 1, 1],
    "conv_attn.bias": [1],
    "mlp_add.fc1.weight": [8, 64, 1, 1],
    "mlp_add.fc1.bias": [8],
    "mlp_add.norm.weight": [8],
    "mlp_add.norm.bias": [8],
    "mlp_add.fc2.weight": [64, 8, 1, 1],
    "mlp_add.fc2.bias": [64],
}


def read_span(start, length, local):
    assert 0 < length <= 256 * 1024
    if local is not None:
        with Path(local).open("rb") as stream:
            stream.seek(start)
            data = stream.read(length)
    else:
        span = f"{start}-{start + length - 1}"
        request = Request(SOURCE, headers={"Range": "bytes=" + span, "Accept-Encoding": "identity"})
        with urlopen(request, timeout=40) as response:
            if response.status != 206 or not response.headers.get(
                    "Content-Range", "").startswith(f"bytes {span}/"):
                raise ValueError(f"server ignored range {span}")
            data = response.read(length + 1)
    if len(data) != length:
        raise ValueError("incomplete range")
    return data


def load(local=None):
    length, = unpack("<Q", read_span(0, 8, local))
    header = read_span(8, length, local)
    specs = json.loads(header)
    fields = {k.removeprefix(PREFIX) for k in specs if k.startswith(PREFIX)}
    if fields != set(SPECS):
        raise ValueError("mapping", sorted(fields), sorted(specs)[:14])
    receipt = {"revision": REVISION, "prefix": PREFIX, "header_size": length,
               "header_sha256": sha256(header).hexdigest(), "ranges": {}}
    params = {}
    for key, shape in SPECS.items():
        spec = specs[PREFIX + key]
        if spec["dtype"] != "F32" or spec["shape"] != shape:
            raise ValueError(key, spec)
        lo, hi = spec["data_offsets"]
        offset = 8 + length + lo
        raw = read_span(offset, hi - lo, local)
        receipt["ranges"][key] = {
            "offset": offset, "length": len(raw), "sha256": sha256(raw).hexdigest()
        }
        array = [Fraction(x) for x, in iter_unpack("<f", raw)]
        if len(shape) == 4:
            array = [array[i:i + shape[1]] for i in range(0, len(array), shape[1])]
        params[key] = array
    return params, receipt
