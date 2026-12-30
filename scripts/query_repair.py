"""Isolate the removable query-constant error on frozen TinyViT probes."""

import json
from hashlib import sha256
from pathlib import Path

import torch

from tinyvit_delivery import digest, errors, prepare
from tinyvit_return import BLOBS, load_network, sample_batch
from value_delivery import HEADS, INPUTS, RESULT, ROWS, two_of_four

PREVIOUS = Path(__file__).resolve().parents[1] / "reports/statistics/2026-12-30-value-delivery" / RESULT
RECORD = Path("query-repair.json")
TOKENS = 49


def integer_masses(probs):
    """Round probability rows to mass 255, ties resolved by token order."""
    target = probs.double() * 255
    floor = target.floor().long()
    left = 255 - floor.sum(dim=-1, keepdim=True)
    assert left.min() >= 0 and left.max() <= TOKENS
    order = torch.argsort(target - floor, descending=True, stable=True)
    assigned = floor + (order.argsort() < left)
    assert assigned.min() >= 0 and torch.all(assigned.sum(dim=-1) == 255)
    return assigned.sum(dim=-2)


def apply_heads(weights, vector):
    return torch.matmul(weights, vector.unsqueeze(-1)).squeeze(-1)


def finite_products(dense, codes, probs):
    """One aggregate per head. The existing approximate branch retains its original scores."""
    mass = integer_masses(probs)
    denom = TOKENS * 255
    vector = mass @ codes.long()
    assert vector.abs().max() <= 255 * denom
    total = torch.zeros_like(apply_heads(dense.long(), vector))
    quotient = vector
    for shift in range(3):
        digit = (quotient + 128) % 256 - 128
        term = apply_heads(dense.long(), digit)
        total += term * (256**shift)
        quotient = (quotient - digit) // 256
    assert torch.all(quotient == 0) and torch.equal(total, apply_heads(dense.long(), vector))
    rounded = (((vector.double() / denom + 255) / 2).round().clamp(0, 255) * 2 - 255).long()
    return total.double() / denom, apply_heads(dense.long(), rounded).double(), {
        "mass_digest": digest(mass),
        "peak_mass": int(mass.max()),
        "peak_numerator": int(vector.abs().max()),
        "peak_product": int(total.abs().max()),
    }


def restore(module, hidden, saved):
    v, p, scale, offset, packed = prepare(module)
    dense = torch.from_numpy(v).float()
    sparse = torch.from_numpy(two_of_four(v)).float()
    projection = torch.from_numpy(p.transpose(1, 0, 2).reshape(INPUTS, INPUTS)).float() * scale
    x = module.norm(hidden)
    qkv = module.qkv(x).reshape(len(BLOBS), TOKENS, HEADS, 3, ROWS)
    query, key, _ = (part.transpose(1, 2) for part in qkv.unbind(3))
    scores = query * module.scale @ key.transpose(-2, -1)
    probs = (scores + module.get_attention_biases(hidden.device)).softmax(dim=-1)
    step = x.abs().amax(dim=(1, 2), keepdim=True) / 255
    index = ((x / step + 255) / 2).round().clamp(0, 255).int()
    assert digest(index) == saved["activation_index_sha256"]
    assert digest(probs) == saved["attention_sha256"]
    codes = 2 * index - 255
    routed = (index // 16) * 32 + 15 - 255

    def values(units, matrix):
        raw = units.float() @ matrix.reshape(INPUTS, INPUTS).T
        signal = raw * step
        return signal.reshape(len(BLOBS), TOKENS, HEADS, ROWS).transpose(1, 2)

    def project(heads):
        combined = heads.transpose(1, 2).reshape_as(hidden)
        return combined.float() @ projection.T + offset

    v_sparse = values(routed, sparse)
    mixed = probs @ v_sparse
    approx = project(mixed)
    approx_mean = mixed.double().mean(dim=2)
    raw_input = codes.double() * step.double()

    # Each correction below has access only to the source, static weights,
    # observable score summaries and the approximate branch.
    uniform = raw_input.mean(dim=1, keepdim=True)
    mean_value = apply_heads(dense.double(), uniform)
    local = mean_value - v_sparse.double().mean(dim=2)
    centered = raw_input - uniform
    center_step = centered.abs().amax(dim=(1, 2), keepdim=True).clamp_min(1e-20) / 15
    center_code = ((centered / center_step + 15) / 2).round().clamp(0, 15) * 2 - 15
    residual = (center_code * center_step).float() @ sparse.reshape(INPUTS, INPUTS).T
    residual = residual.reshape(len(BLOBS), TOKENS, HEADS, ROWS).transpose(1, 2)
    early = project((probs @ residual).double() + mean_value.unsqueeze(2))

    profile = probs.double().mean(dim=2)
    shared = profile.mean(dim=1, keepdim=True)
    shared_delta = apply_heads(dense.double(), shared @ raw_input) - (
        shared.unsqueeze(-1) * v_sparse.double()
    ).sum(dim=2)
    score_delta = apply_heads(dense.double(), profile @ raw_input) - approx_mean
    digits, rounded, audit = finite_products(dense, codes, probs)
    shifts = {
        "uniform": local,
        "shared_profile": shared_delta,
        "score": score_delta,
        "digits": digits * step.double() - approx_mean,
        "one_byte": rounded * step.double() - approx_mean,
    }
    outputs = {"routed4": approx, "center_first": early}
    for name, shift in shifts.items():
        outputs[name] = project(mixed.double() + shift.unsqueeze(2))

    # The dense token product is confined to the reference and identity checks.
    reference = project(probs @ values(codes, dense))
    outputs["dense"] = reference
    error = reference.double() - approx.double()
    ideal = error.mean(dim=1, keepdim=True)
    observed = outputs["score"].double() - approx.double()
    norm = error.square().sum(dim=(1, 2))
    removable = TOKENS * ideal.square().sum(dim=(1, 2))
    residual_energy = (error - ideal).square().sum(dim=(1, 2))
    torch.testing.assert_close(removable + residual_energy, norm, rtol=1e-10, atol=1e-10)
    actual = (error - observed).square().sum(dim=(1, 2))
    torch.testing.assert_close(actual, residual_energy, rtol=1e-4, atol=1e-6)
    audit.update(
        squared_error=norm.tolist(),
        removable=removable.tolist(),
        residual=residual_energy.tolist(),
        discrepancy_max_abs=float((observed - ideal).abs().max()),
        relative_shift_difference=float((observed - ideal).norm() / error.norm()),
    )
    return outputs, audit, packed


def run_block(model, batch, module, saved, original):
    results = {}

    def capture(attention, inputs, output):
        results["prepared"] = restore(attention, inputs[0], saved)

    handle = module.register_forward_hook(capture)
    try:
        assert torch.equal(model(batch), original)
    finally:
        handle.remove()
    outputs, audit, packed = results["prepared"]
    logits = {}
    for name in outputs:
        handle = module.register_forward_hook(lambda m, args, current: outputs[name])
        try:
            logits[name] = model(batch)
        finally:
            handle.remove()
        assert torch.isfinite(logits[name]).all()
    for name in ("dense", "routed4"):
        assert digest(logits[name]) == saved["traces"][name]["logits_sha256"]
    traces = {
        name: {
            "attention": errors(tensor, outputs["dense"]),
            "logits": errors(logits[name], logits["dense"]),
            "original_logits": errors(logits[name], original),
            "top1": logits[name].argmax(dim=1).tolist(),
            "logits_sha256": digest(logits[name]),
        }
        for name, tensor in outputs.items()
    }
    return {"audit": audit, "traces": traces}, packed


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    previous = json.loads(PREVIOUS.read_text())
    root = Path("tinyvit-inputs")
    root.mkdir(exist_ok=True)
    model = load_network(root)
    batch = sample_batch(model, root)
    blocks = model.stages[3].blocks
    for block in blocks:
        block.attn.fused_attn = False
    original = model(batch)
    assert digest(original) == previous["original_logits_sha256"]
    data, raw = [], bytearray()
    for block, saved in zip(blocks, previous["observations"], strict=True):
        report, packed = run_block(model, batch, block.attn, saved, original)
        raw.extend(packed)
        data.append(report)
    assert sha256(raw).hexdigest() == previous["certificate"]["weights_sha256"]
    result = {
        "previous_sha256": sha256(PREVIOUS.read_bytes()).hexdigest(),
        "probes": list(BLOBS), "original_top1": original.argmax(dim=1).tolist(),
        "blocks": data,
    }
    RECORD.write_text(json.dumps(result, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
