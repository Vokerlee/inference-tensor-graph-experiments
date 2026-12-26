"""Bounded MobileNetV2 input trace. No serialized Python or model package."""

from hashlib import sha1, sha256
from io import BytesIO
import json
from urllib.request import urlopen

import numpy as np
from PIL import Image


MODEL_ID = "5afa12513b048c79b9147a5d210e9bdc50035481"
MODEL_URL = f"https://huggingface.co/timm/mobilenetv2_100.ra_in1k/resolve/{MODEL_ID}/model.safetensors"
MODEL_DIGEST = "55ea4fb3a96010b933710ebf44fc965b070d5cd054d3f35e44f2d1320b4a714e"
IMAGE_ID = "a160f384523ac70173d069954b7084bee79fb68e"
IMAGE_URL = f"https://raw.githubusercontent.com/scikit-image/scikit-image/{IMAGE_ID}/skimage/data/astronaut.png"
IMAGE_BLOB = "834cda0012478c5edc8d43bade96d315dedeaab4"


def download(url, size):
    with urlopen(url, timeout=70) as stream:
        data = stream.read(size + 1)
    if len(data) != size:
        raise ValueError(url, len(data))
    return data


def parameters():
    raw = download(MODEL_URL, 14184144)
    if sha256(raw).hexdigest() != MODEL_DIGEST:
        raise ValueError("Unexpected checkpoint")
    start = int.from_bytes(raw[:8], "little") + 8
    header = json.loads(raw[8:start])
    fields = {}
    for key, spec in header.items():
        if key == "__metadata__" or key.endswith("num_batches_tracked"):
            continue
        if spec["dtype"] != "F32":
            raise ValueError(key, spec)
        lo, hi = spec["data_offsets"]
        values = np.frombuffer(raw, "<f4", (hi - lo) // 4, start + lo)
        fields[key] = values.reshape(spec["shape"]).astype(np.float64)
    return fields


def image():
    raw = download(IMAGE_URL, 791555)
    if sha1(b"blob 791555\0" + raw).hexdigest() != IMAGE_BLOB:
        raise ValueError("Unexpected image")
    with Image.open(BytesIO(raw)) as original:
        square = original.convert("RGB").resize((256, 256), Image.Resampling.BICUBIC)
        rgb = np.asarray(square.crop((16, 16, 240, 240))) / 255.0
    return (rgb - (0.485, 0.456, 0.406)) / (0.229, 0.224, 0.225)


def normalize(x, fields, name, activate=True):
    mean = fields[name + ".running_mean"]
    inv_std = 1 / np.sqrt(fields[name + ".running_var"] + 1e-5)
    y = (x - mean) * inv_std * fields[name + ".weight"] + fields[name + ".bias"]
    return np.clip(y, 0, 6) if activate else y


def convolution(x, weights, stride=1):
    if weights.shape[-2:] == (1, 1):
        return x @ weights[:, :, 0, 0].T
    padded = np.pad(x, ((1, 1), (1, 1), (0, 0)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(0, 1))
    windows = windows[::stride, ::stride]
    if weights.shape[1] == 1:
        return np.einsum("xycij,cij->xyc", windows, weights[:, 0])
    return np.einsum("xycij,ocij->xyo", windows, weights)


def prefix(fields):
    """Stop immediately before conv_head. NHWC without a batch axis."""
    x = normalize(convolution(image(), fields["conv_stem.weight"], 2), fields, "bn1")
    for group, (count, stride) in enumerate(((1, 1), (2, 2), (3, 2), (4, 2),
                                              (3, 1), (3, 2), (1, 1))):
        for index in range(count):
            key = f"blocks.{group}.{index}."
            previous = x
            if group:
                x = convolution(x, fields[key + "conv_pw.weight"])
                x = normalize(x, fields, key + "bn1")
            x = convolution(x, fields[key + "conv_dw.weight"], stride if index == 0 else 1)
            x = normalize(x, fields, key + ("bn2" if group else "bn1"))
            x = convolution(x, fields[key + ("conv_pwl.weight" if group else "conv_pw.weight")])
            x = normalize(x, fields, key + ("bn3" if group else "bn2"), activate=False)
            if index:
                x = previous + x
    assert x.shape == (7, 7, 320)
    return x.reshape(49, 320)


def logits(fields, head):
    pooled = normalize(head, fields, "bn2").mean(axis=0)
    return fields["classifier.weight"] @ pooled + fields["classifier.bias"]
