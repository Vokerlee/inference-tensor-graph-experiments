"""Evaluate the frozen split-return prediction at the six TinyViT K256 QKV layers."""

from hashlib import sha1, sha256
from io import BytesIO
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from PIL import Image
from safetensors.torch import load_file
import timm
from timm.data import create_transform, resolve_model_data_config
import torch

from return_port import ReturnPlan, arithmetic_controls


MODEL = "tiny_vit_11m_224.dist_in22k_ft_in1k"
REVISION = "47df2afc2abd1405d5917a6ceabf9b921ca3d5ad"
DIGEST = "b08354fdef9d217fc07df517162c1ae6f473e091c48b9575dc339e0bd538b1b6"
IMAGES = "a160f384523ac70173d069954b7084bee79fb68e"
BLOBS = {
    "astronaut.png": "834cda0012478c5edc8d43bade96d315dedeaab4",
    "camera.png": "cdb3405d0086639638a13a2c72bfb646060180e2",
    "chelsea.png": "fae212d2befa8926f05d7cf06c799f06b81545ab",
    "coffee.png": "f8350bf7e6e22734667f8c86fd230a741370fbcb",
    "grass.png": "ad94f989fb34add3e83a98f2232971106a69afda",
    "gravel.png": "bfc8579aea31cb7728fcd3fcfdfb6a9da9759bec",
    "hubble_deep_field.jpg": "50c1b81aea1d565d78741387b5279bbed0ba4ce8",
    "rocket.jpg": "32bdd33960c60d012fc71b5fd80a7ccc24d3b906",
}


def fetch(url, limit):
    with urlopen(url, timeout=60) as response:
        payload = response.read(limit + 1)
    if len(payload) > limit:
        raise ValueError(f"Oversized response for {url}")
    return payload


def load_network(root):
    path = root / "model.safetensors"
    if not path.exists():
        url = f"https://huggingface.co/timm/{MODEL}/resolve/{REVISION}/model.safetensors"
        path.write_bytes(fetch(url, 44_070_040))
    if sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unexpected checkpoint")
    model = timm.create_model(MODEL, pretrained=False).eval()
    model.load_state_dict(load_file(path))
    return model


def sample_batch(model, root):
    transform = create_transform(**resolve_model_data_config(model), is_training=False)
    images = []
    for name, blob in BLOBS.items():
        path = root / name
        if not path.exists():
            url = f"https://raw.githubusercontent.com/scikit-image/scikit-image/{IMAGES}/skimage/data/{name}"
            path.write_bytes(fetch(url, 1_000_000))
        raw = path.read_bytes()
        if sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() != blob:
            raise ValueError(f"Unexpected image {name}")
        images.append(transform(Image.open(BytesIO(raw)).convert("RGB")))
    return torch.stack(images)


def codes(tensor, peak):
    scale = tensor.abs().amax(dim=-1, keepdim=True) / peak
    scale = torch.where(scale == 0, 1.0, scale)
    values = (tensor / scale).round().clamp(-peak, peak).to(torch.int32)
    return values.numpy(), scale


def fingerprint(array):
    return sha256(array.astype("i1").tobytes()).hexdigest()


def counts(mask):
    return mask.reshape(len(BLOBS), 196, 6).sum(axis=1).tolist()


def projection_hook(record=None):
    def replace(module, inputs, output):
        (source,) = inputs
        rows, input_step = codes(source.reshape(-1, 256), 127)
        weights, weight_step = codes(module.weight, 7)
        assert rows.shape == (len(BLOBS) * 196, 256)
        if record is None:
            dot = rows @ weights.T
        else:
            plan = ReturnPlan.compile(weights)
            dot, fast, squared, oracle = plan.apply(rows)
            block = {
                "activation_digest": fingerprint(rows),
                "weight_digest": fingerprint(weights),
                "static": plan.static,
                "mass_thresholds": plan.mass.tolist(),
                "mass": counts(fast),
                "squared_norm": counts(squared),
                "oracle": counts(oracle),
                "both_endpoints": int(((rows.min(1) == -127) & (rows.max(1) == 127)).sum()),
            }
            record.append(block)
            print("block", len(record), plan.static, "fast", int(fast.sum()), flush=True)
        result = torch.from_numpy(dot).float() * input_step * weight_step.T
        if module.bias is not None:
            result = result + module.bias
        return result.reshape_as(output)

    return replace


def run_projection(model, batch, record=None):
    blocks = model.stages[2].blocks
    assert len(blocks) == 6
    hooks = [b.attn.qkv.register_forward_hook(projection_hook(record)) for b in blocks]
    try:
        return model(batch)
    finally:
        for hook in hooks:
            hook.remove()


def summarize(blocks):
    assert len(blocks) == 6
    totals = {
        key: int(sum(np.sum(block[key]) for block in blocks))
        for key in ("mass", "squared_norm", "oracle")
    }
    states = [block["static"] for block in blocks]
    excluded = [s["excluded_under_any_partition"] for s in states]
    rows = len(BLOBS) * 196
    base = rows * 6 * len(blocks)
    issues = 2 * base - totals["mass"]
    static_floor = 128 * base + rows * sum(excluded)
    static_choices = {
        key: base + rows * sum(s[key]["native_panels_needing_fallback"] for s in states)
        for key in ("native", "serpentine")
    }
    return {
        "one_issue_counts": totals,
        "row_panels": base,
        "mass_policy_issues": issues,
        "static_column_slot_floor": static_floor,
        "static_issues": static_choices,
        "blocks_excluding_at_least_one_column": sum(bool(n) for n in excluded),
        "predictions": {
            "four_blocks": sum(bool(n) for n in excluded) >= 4,
            "ninety_percent": 10 * totals["mass"] >= 9 * base,
            "below_fractional_floor": 128 * issues < static_floor,
        },
    }


@torch.inference_mode()
def main():
    arithmetic_controls()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root = Path("tinyvit-inputs")
    root.mkdir(exist_ok=True)
    model = load_network(root)
    batch = sample_batch(model, root)
    original = model(batch)
    reference = run_projection(model, batch)
    blocks = []
    guarded = run_projection(model, batch, blocks)
    assert torch.isfinite(guarded).all() and torch.equal(reference, guarded)
    data = {
        "model": MODEL,
        "revision": REVISION,
        "images": list(BLOBS),
        "blocks": blocks,
        "summary": summarize(blocks),
        "guarded_logits_equal": True,
        "reference_top1": reference.argmax(1).tolist(),
        "original_top1": original.argmax(1).tolist(),
        "original_logit_max_abs_change": (reference - original).abs().amax(1).tolist(),
        "reference_logits_sha256": sha256(reference.numpy().tobytes()).hexdigest(),
    }
    print(data["summary"], flush=True)
    Path("tinyvit-return.json").write_text(json.dumps(data, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
