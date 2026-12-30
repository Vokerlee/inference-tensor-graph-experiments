"""Intervene on one final TinyViT value path at a time."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from tinyvit_return import BLOBS, DIGEST, MODEL, REVISION, codes, load_network, sample_batch
from value_delivery import HEADS, INPUTS, OPERATOR, RADIUS, RESULT, ROWS, certify, operators


def prepare(module):
    weight = module.qkv.weight.reshape(HEADS, 3, ROWS, INPUTS)[:, 2].reshape(INPUTS, INPUTS)
    values, value_scales = codes(weight, 7)
    folded = module.proj.weight * value_scales.T
    scale = folded.abs().max() / 127
    output = (folded / scale).round().clamp(-127, 127).to(torch.int32)
    bias = module.qkv.bias.reshape(HEADS, 3, ROWS)[:, 2].reshape(INPUTS)
    offset = module.proj(bias)
    v = values.reshape(HEADS, ROWS, INPUTS)
    p = output.reshape(INPUTS, HEADS, ROWS).permute(1, 0, 2).numpy()
    packed = np.stack((v, p.transpose(0, 2, 1))).astype("i1").tobytes()
    return v, p, scale, offset, packed


def errors(output, reference):
    delta = (output - reference).reshape(len(BLOBS), -1).double()
    original = reference.reshape(len(BLOBS), -1).double()
    return {
        "squared_error": delta.square().sum(dim=1).tolist(),
        "squared_reference": original.square().sum(dim=1).tolist(),
        "max_absolute": delta.abs().amax(dim=1).tolist(),
    }


def digest(tensor):
    return sha256(tensor.contiguous().numpy().tobytes()).hexdigest()


def intervene(model, batch, module, original):
    assert (module.num_heads, module.key_dim, module.val_dim) == (HEADS, ROWS, ROWS)
    v, p, scale, offset, packed = prepare(module)
    certificate, arms = operators(v, p)
    output_weight = torch.from_numpy(p.transpose(1, 0, 2).reshape(INPUTS, INPUTS)).float() * scale
    traces = {}
    anchor = {}

    def visit(name, weights, widths):
        def replace(attention, inputs, output):
            (hidden,) = inputs
            assert hidden.shape == (len(BLOBS), 49, INPUTS)
            x = attention.norm(hidden)
            qkv = attention.qkv(x).reshape(len(BLOBS), 49, HEADS, 3, ROWS)
            query, key, values = (part.transpose(1, 2) for part in qkv.unbind(3))
            scores = query * attention.scale @ key.transpose(-2, -1)
            probs = (scores + attention.get_attention_biases(hidden.device)).softmax(dim=-1)
            baseline = (probs @ values).transpose(1, 2).reshape_as(hidden)
            torch.testing.assert_close(attention.proj(baseline), output, atol=1e-5, rtol=1e-5)

            step = x.abs().amax(dim=(1, 2), keepdim=True) / RADIUS
            assert torch.all(step > 0)
            index = ((x / step + RADIUS) / 2).round().clamp(0, RADIUS).to(torch.int32)
            factor = torch.from_numpy(1 << (8 - widths))
            centers = (index // factor) * (2 * factor) + factor - 1 - RADIUS
            weight = torch.from_numpy(weights.reshape(INPUTS, INPUTS)).float()
            raw = centers.float() @ weight.T
            assert raw.abs().max() <= INPUTS * RADIUS * 7
            decoded = raw * step
            heads = decoded.reshape(len(BLOBS), 49, HEADS, ROWS).transpose(1, 2)
            mixture = (probs @ heads).transpose(1, 2).reshape_as(hidden)
            changed = mixture @ output_weight.T + offset
            if name == "dense":
                anchor.update(probs=digest(probs), index=digest(index), v=decoded, output=changed)
            assert digest(probs) == anchor["probs"] and digest(index) == anchor["index"]
            traces[name] = {
                "code_value": errors(decoded, anchor["v"]),
                "projected": errors(changed, anchor["output"]),
                "vs_original_attention": errors(changed, output),
            }
            return changed

        handle = module.register_forward_hook(replace)
        try:
            logits = model(batch)
        finally:
            handle.remove()
        assert name in traces and torch.isfinite(logits).all()
        if name == "dense":
            anchor["logits"] = logits
        traces[name].update(
            logits=errors(logits, anchor["logits"]),
            vs_original_logits=errors(logits, original),
            top1=logits.argmax(dim=1).tolist(),
            logits_sha256=digest(logits),
        )

    for name, (weights, widths) in arms.items():
        visit(name, weights, widths)
    return certificate, {
        "attention_sha256": anchor["probs"],
        "activation_index_sha256": anchor["index"],
        "folded_scale": float(scale),
        "traces": traces,
    }, packed


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root = Path("tinyvit-inputs")
    root.mkdir(exist_ok=True)
    model = load_network(root)
    batch = sample_batch(model, root)
    blocks = model.stages[3].blocks
    assert len(blocks) == 2
    for block in blocks:
        block.attn.fused_attn = False
    original = model(batch)
    records, checks, raw = [], [], bytearray()
    for block in blocks:
        proof, observations, weights = intervene(model, batch, block.attn, original)
        raw.extend(weights)
        records.append(observations)
        checks.append(proof)
    Path(OPERATOR).write_bytes(raw)
    certificate = certify(raw)
    assert certificate["blocks"] == checks
    report = {
        "model": MODEL, "revision": REVISION, "checkpoint_sha256": DIGEST,
        "probes": BLOBS, "original_top1": original.argmax(dim=1).tolist(),
        "original_logits_sha256": digest(original), "certificate": certificate,
        "observations": records,
    }
    Path(RESULT).write_text(json.dumps(report, separators=(",", ":")) + "\n")
    print(certificate["routed4_wins"], flush=True)


if __name__ == "__main__":
    main()
