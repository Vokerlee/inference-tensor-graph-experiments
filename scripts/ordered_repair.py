"""Audit exact W4/U4 convolution service at a matrix and column-path join."""

import hashlib
import heapq
import itertools
import json
import sys
from collections import Counter
from pathlib import Path

import torch

import activation_plane_service as source

TILE = 64
LIMIT = 4
ROOT = Path("inputs")
REFERENCE = Path("reports/statistics/2026-12-30-activation-plane-service/inputs.json")


def optimum(labels):
    """Reverse deadline selection, with unlimited pending column work."""
    selected = []
    cost = slots = 0
    for job in reversed(labels):
        slots += 1 + (job > 0)
        if job:
            cost += job + 1
            heapq.heappush(selected, -job - 1)
            if cost > slots - 1:
                cost += heapq.heappop(selected)
    return slots - len(selected)


def relaxed(labels):
    """Allow arbitrary ordering and hide even the initial release."""
    jobs = sorted(job for job in labels if job)
    dense = len(labels) + len(jobs)
    best, total = dense, 0
    for k, job in enumerate(jobs, 1):
        total += job
        best = min(best, max(dense - k, total))
    return best


def bounded(labels, limit):
    """Minimum join time indexed by pending service after each admission."""
    costs = {0: 0}
    for job in labels:
        updated = {}
        duration = 1 + (job > 0)
        for wait, time in costs.items():
            left = max(0, wait - duration)
            updated[left] = min(updated.get(left, sys.maxsize), time + duration)
            if 0 < job <= limit:
                pause = max(0, wait - 1 + job - limit)
                left = max(0, wait - 1 - pause) + job
                updated[left] = min(updated.get(left, sys.maxsize), time + 1 + pause)
        costs = updated
    return min(wait + time for wait, time in costs.items())


def enumerate_paths(labels, limit):
    """Independent clocks and explicit stalls for testing small calendars."""
    best = 2 * len(labels)
    for choices in itertools.product((False, True), repeat=len(labels)):
        matrix = side = 0
        for send, job in zip(choices, labels):
            matrix += 1
            if send and 0 < job <= limit:
                while max(matrix, side) + job > matrix + limit:
                    matrix += 1
                side = max(matrix, side) + job
            elif job:
                matrix += 1
        best = min(best, max(matrix, side))
    return best


def controls():
    checked = 0
    for labels in itertools.product((0, 1, 2, 4, 5), repeat=5):
        assert enumerate_paths(labels, 25) == optimum(labels)
        assert enumerate_paths(labels, LIMIT) == bounded(labels, LIMIT)
        checked += 1
    for tail in ((0, 0, 0, 0), (1, 1, 1, 0)):
        labels = (2, 2, 2) + (1,) * 64 + tail
        assert bounded(labels, LIMIT) == len(labels) + int(tail[0] == 1)
    return checked


def service(labels):
    """One tap of a spatial tile. A -1 has already bypassed both paths."""
    live = [job for job in labels if job >= 0]
    n = len(live)
    dense = n + sum(job > 0 for job in live)
    first = side = routed = secondary = max_pending = 0
    fixed_side = cheap = 0
    for index, job in enumerate(live, start=1):
        first += 1
        if job:
            fixed_side = max(fixed_side, index) + job
            if job == 1:
                cheap += 1
            finish = max(first, side) + job
            if finish <= first + LIMIT:
                side = finish
                routed += 1
                secondary += job
                max_pending = max(max_pending, finish - first)
            else:
                first += 1
    causal = max(first, side)
    vector = max(n, fixed_side)
    unit = dense - cheap + int(bool(n and live[-1] == 1))
    oracle = optimum(live)
    finite = bounded(live, LIMIT)
    free = relaxed(live)
    assert n <= free <= oracle <= finite <= min(dense, causal, unit)
    assert oracle <= min(dense, vector)
    assert first == dense - routed
    return dict(
        taps=1, zero=len(labels) - n, wide=n, dense=dense, vector=vector,
        fixed=min(dense, vector), unit=unit, causal=causal, finite=finite,
        full=oracle, reordered_floor=free, sent=routed, side_ticks=secondary,
        drain=max(0, side - first), filled=int(max_pending == LIMIT),
        serialized=dense - routed + secondary, losses=int(causal > min(dense, vector)),
        per_tap_setup=len(labels) + 8,
    )


def labels_and_products(codes, kernels):
    """Decompose each site and check the sparse add against a direct dot."""
    sites = codes.view(64, 9, -1).permute(1, 2, 0).contiguous().to(torch.int16)
    assert 0 <= sites.min() and sites.max() <= 15
    lower, upper = sites & 3, sites >> 2
    low_count, high_count = [
        (part != 0).view(9, -1, 16, 4).sum(dim=2).amax(dim=2)
        for part in (lower, upper)
    ]
    peak = sites.amax(dim=2)
    shift2 = (peak <= 6) & ((sites & 1).sum(dim=2) == 0)
    shift4 = low_count == 0
    one = (peak <= 3) | shift2 | shift4
    cheaper_low = low_count < high_count
    extra = torch.where(cheaper_low, low_count, high_count).masked_fill(one, 0)
    ideal = torch.minimum((lower != 0).sum(dim=2), (upper != 0).sum(dim=2))
    ideal = ((ideal + 3) // 4).masked_fill(one, 0)
    assert (ideal <= extra).all()
    extra.masked_fill_(peak == 0, -1)
    ideal.masked_fill_(peak == 0, -1)

    shift = torch.where(shift4, 2, shift2.long())
    dense = torch.where(cheaper_low[..., None], upper, lower)
    dense = torch.where(one[..., None], sites >> shift[..., None], dense)
    shift = torch.where(one, shift, 2 * cheaper_low.long())
    other = torch.where(cheaper_low[..., None], lower, upper).masked_fill(one[..., None], 0)
    assert dense.max() <= 3 and other.max() <= 3
    scale = torch.where(cheaper_low, 1, 4)
    assert torch.equal((dense << shift[..., None]) + other * scale[..., None], sites)

    accum = torch.zeros(sites.size(1), 64)
    for tap, weights in enumerate(kernels.view(64, 64, 9).unbind(dim=2)):
        partial = (dense[tap].float() @ weights.T) * (1 << shift[tap])[:, None]
        rows, lanes = other[tap].nonzero(as_tuple=True)
        multipliers = other[tap, rows, lanes] * scale[tap, rows]
        partial.index_add_(0, rows, weights.T[lanes] * multipliers[:, None])
        accum += partial
    assert accum.abs().max() <= 64 * 9 * 7 * 15
    assert torch.equal(accum.T, kernels @ codes)
    return extra, ideal, accum.T.contiguous()


class Projection(torch.nn.Module):
    """Two evaluators share only the input convention and the final rescale."""

    def __init__(self, layer):
        super().__init__()
        w = layer.weight.flatten(1)
        self.step = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-20) / 7
        self.kernels = (w / self.step).round()
        assert self.kernels.abs().max() <= 7
        self.bias = layer.bias[:, None]
        self.audit = False
        self.stats = None

    def forward(self, x):
        assert x.min() >= 0
        patches = source.columns(x)
        if self.audit:
            powers, _ = source.shifts(x)
            step = 2.0 ** torch.nn.functional.max_pool2d(powers, 3, 1, 1).flatten()
            labels, ideal, dots = labels_and_products((patches / step).round(), self.kernels)
            self.stats = account(labels, ideal)
        else:
            peak = patches.amax(dim=0).double()
            step = 2.0 ** torch.ceil(torch.log2((peak / 15).clamp_min(2.0 ** -120))).float()
            dots = self.kernels @ (patches / step).round()
        return ((dots * self.step) * step + self.bias).view_as(x)


def account(labels, ideal):
    totals, histogram = Counter(), Counter()
    assert labels.size(1) % TILE == 0
    for actual, pooled in zip(labels.view(-1, TILE).tolist(), ideal.view(-1, TILE).tolist()):
        stats = service(actual)
        totals.update(stats)
        histogram.update(actual)
        free_banks = optimum([job for job in pooled if job >= 0])
        assert free_banks <= stats["full"]
        totals["no_bank_oracle"] += free_banks
    totals.update(outputs=labels.size(1), integer_sums=64 * labels.size(1))
    return dict(counts=dict(totals), histogram=dict(sorted(histogram.items())),
                label_sha256=digest(labels.to(torch.int8)))


def digest(tensor):
    return hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()


def summary(stats):
    totals = Counter()
    for item in stats:
        totals.update(item["counts"])
    overhead = totals["per_tap_setup"] + totals["outputs"]
    totals["common"] = overhead
    totals["local_charged_margin"] = totals["fixed"] - totals["causal"] - 2 * totals["taps"]
    totals["preview_margin"] = totals["causal"] - totals["full"] - 2 * totals["taps"]
    return dict(totals)


@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    hashes = json.loads(REFERENCE.read_text())
    for name in source.HELD_OUT.split() + ["taesd.py"] + [
        f"{model}_{part}.pth" for model in ("taesd", "taesdxl") for part in ("encoder", "decoder")
    ]:
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == hashes[name]
    sys.path.insert(0, str(ROOT.resolve()))
    from taesd import TAESD, Block

    out = Path("out")
    out.mkdir(exist_ok=True)
    metadata = dict(controls=controls(), input_manifest=hashlib.sha256(REFERENCE.read_bytes()).hexdigest())
    (out / "checks.json").write_text(json.dumps(metadata, indent=2) + "\n")
    for name in ("taesd", "taesdxl"):
        model = TAESD(str(ROOT / f"{name}_encoder.pth"), str(ROOT / f"{name}_decoder.pth")).eval()
        inputs = {}
        for file in source.HELD_OUT.split():
            latent = model.encoder(source.image(ROOT / file))
            inputs[file] = (latent, model.decoder(latent.clone()).clamp(0, 1))

        layers = []
        for block in model.decoder:
            if isinstance(block, Block):
                for index in (2, 4):
                    block.conv[index] = Projection(block.conv[index])
                    layers.append(block.conv[index])
        assert len(layers) == 20
        results = {}
        for file, (latent, reference) in inputs.items():
            for layer in layers:
                layer.audit = False
            standard = model.decoder(latent.clone())
            for layer in layers:
                layer.audit = True
            routed = model.decoder(latent.clone())
            assert torch.equal(standard, routed) and torch.isfinite(routed).all()
            stats = [layer.stats for layer in layers]
            results[file] = dict(layers=stats, totals=summary(stats), rgb_sha256=digest(routed),
                                 mse=float((routed.clamp(0, 1) - reference).square().mean()))
            print(name, file, results[file]["totals"], flush=True)
        aggregate = summary(layer for case in results.values() for layer in case["layers"])
        (out / f"{name}.json").write_text(json.dumps(dict(totals=aggregate, cases=results), indent=2) + "\n")


if __name__ == "__main__":
    run()
