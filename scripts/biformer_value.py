"""Replay all routed stage-three blocks and measure changes to final logits."""

from hashlib import sha1, sha256
from io import BytesIO
import json
from pathlib import Path
from unittest.mock import patch
from urllib.request import urlopen

from birder.model_registry import registry
from birder.net import biformer
import numpy as np
from PIL import Image
import torch

from routed_low_word import Envelope, controls, tail_plan


MODEL = "biformer_s_il-all"
REVISION = "b4faf9f5b532daa05c32dec3a2e57695859769fe"
DIGEST = "ecce546d5adde5cc335a98245b9cc7fddb0ba43628b0d105d974ae6537cbacf7"
IMAGES = "a160f384523ac70173d069954b7084bee79fb68e"
BLOBS = {
    "astronaut.png": "834cda0012478c5edc8d43bade96d315dedeaab4",
    "camera.png": "cdb3405d0086639638a13a2c72bfb646060180e2",
    "chelsea.png": "fae212d2befa8926f05d7cf06c799f06b81545ab",
    "coffee.png": "f8350bf7e6e22734667f8c86fd230a741370fbcb",
}
ATTENTION = biformer.regional_routing_attention_torch


def fetch(url, limit):
    with urlopen(url, timeout=90) as response:
        payload = response.read(limit + 1)
    if len(payload) > limit:
        raise ValueError(f"Oversized response for {url}")
    return payload


def network():
    url = f"https://huggingface.co/birder-project/{MODEL}/resolve/{REVISION}/{MODEL}.pt"
    raw = fetch(url, 101_451_482)
    if sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Unexpected checkpoint")
    checkpoint = torch.load(BytesIO(raw), map_location="cpu", weights_only=True)
    net = registry.net_factory("biformer_s", 550, size=(384, 384))
    net.load_state_dict(checkpoint["state"], strict=True)
    return net.eval()


def sample(name, blob):
    url = f"https://raw.githubusercontent.com/scikit-image/scikit-image/{IMAGES}/skimage/data/{name}"
    raw = fetch(url, 1_000_000)
    if sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() != blob:
        raise ValueError(f"Unexpected image {name}")
    image = Image.open(BytesIO(raw)).convert("RGB").resize((384, 384), Image.Resampling.BICUBIC)
    x = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255
    mean = torch.tensor([0.5248, 0.5372, 0.5086])
    std = torch.tensor([0.2135, 0.2103, 0.2622])
    return ((x - mean[:, None, None]) / std[:, None, None])[None]


def reuse(route, drop):
    """Count distinct required words with no sharing, four-query sharing and full sharing."""
    result = {}
    for group in (1, 4, 144):
        base = used = 0
        for i in range(0, 144, group):
            window = slice(i, i + group)
            full = len(np.unique(route[window]))
            base += full
            used += len(np.unique(route[window][~drop[window]]))
        result[f"words_{group}"] = [2 * base, base + used]
    return result


def rounded(numer, total):
    return torch.round(numer.double() / total.double()).int()


def replay(value, route, weights, drop, mode):
    # Per-channel symmetric stage scale, shared by every routed copy.
    seq = biformer._grid2seq(value, (2, 2), 8)[0][0]
    step = (seq.abs().amax(dim=(1, 2), keepdim=True) / 7).clamp_min(1e-12)
    codes = (seq / step).round().clamp(-8, 7).int()
    gathered = codes[:, route].flatten(2, 3)
    p = torch.from_numpy(weights).reshape(144, 8, 4, 64).transpose(0, 1).contiguous().int()
    total = p.sum(dim=-1, keepdim=True)
    reference = rounded(p @ gathered, total)
    if mode == "full":
        out = reference
    else:
        if mode == "tail":
            omitted = torch.from_numpy(drop).repeat_interleave(4, dim=1).int() * 3
        else:
            assert mode == "fixed3"
            omitted = torch.ones((144, 64), dtype=torch.int32)
        lower = gathered & ~omitted[None, :, :, None]
        lo = p @ lower
        width = (p * omitted[None, :, None, :]).sum(dim=-1, keepdim=True)
        assert torch.all(width <= 2 * total)
        low, high = rounded(lo, total), rounded(lo + width, total)
        out = torch.round((low + high).float() / 2).int()
        assert (out - reference).abs().max() <= 1

    grid = biformer._seq2grid((step * out)[None], 12, 12, (2, 2))
    return grid, int((out != reference).sum())


class Recorder:
    def __init__(self, mode, envelope):
        self.mode = mode
        self.envelope = envelope
        self.rows = []

    def __call__(self, query, key, value, **kwargs):
        result, prob = ATTENTION(query, key, value, **kwargs)
        graph = kwargs["region_graph"]
        if graph.shape[-1] != 16:
            return result, prob

        assert kwargs["region_size"] == (2, 2) and value.shape == (1, 256, 24, 24)
        assert prob.shape == (1, 8, 144, 4, 64)
        assert (graph == graph[:, :1]).all()
        route = graph[0, 0].contiguous()
        assert not (route.sort().values.diff() == 0).any()
        p = (32768 * prob[0].double()).round().int().transpose(0, 1).reshape(144, 32, 64).numpy()
        mass = p.reshape(144, 32, 16, 4).sum(axis=-1)
        drop = tail_plan(mass)
        row = dict(
            block=len(self.rows),
            sum_min=int(p.sum(axis=-1).min()),
            sum_max=int(p.sum(axis=-1).max()),
            drops=np.bincount(drop.sum(axis=1), minlength=17).tolist(),
            **reuse(route.numpy(), drop),
        )
        if self.mode == "full":
            row.update(self.envelope.evaluate(row["block"], p, mass, drop))
        if self.mode != "fp32":
            result, row["changed_codes"] = replay(value, route, p, drop, self.mode)
        self.rows.append(row)
        return result, prob


def difference(y, ref):
    return {
        "relative_l2": float((y - ref).norm() / ref.norm()),
        "same_argmax": bool(y.argmax() == ref.argmax()),
    }


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    controls()
    net = network()
    envelope = Envelope()
    results = {}
    for name, blob in BLOBS.items():
        x = sample(name, blob)
        logits = {}
        results[name] = {}
        for mode in ("fp32", "full", "fixed3", "tail"):
            record = Recorder(mode, envelope)
            with patch.object(biformer, "regional_routing_attention_torch", record):
                y = net(x)
            assert y.shape == (1, 550) and torch.isfinite(y).all()
            assert len(record.rows) == 18
            logits[mode] = y
            results[name][mode] = {
                "layers": record.rows,
                "top": int(y.argmax()),
                "vs_fp32": difference(y, logits["fp32"]),
            }
            if mode != "fp32":
                results[name][mode]["vs_full"] = difference(y, logits["full"])
            print(name, mode, int(y.argmax()), flush=True)
    report = {"checkpoint": DIGEST, "fixed_rank_drops": envelope.fixed_ranks(), "results": results}
    path = Path("routed-value.json")
    path.write_text(json.dumps(report, separators=(",", ":"), sort_keys=True) + "\n")
    print(sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
