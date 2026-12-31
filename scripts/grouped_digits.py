"""Replay ordered U4 sites with independently advancing channel groups."""

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

import ordered_repair as baseline

source = baseline.source
TILE = baseline.TILE
OLD = Path("reports/statistics/2026-12-31-ordered-repair")


def prefix_depth(cost):
    """Minimum reservations per group that meet every unlimited prefix."""
    prefix = cost.cumsum(axis=1)
    target = prefix.max(axis=2)
    slack = target[:, :, None] - prefix
    future = np.minimum.accumulate(slack[:, ::-1], axis=1)[:, ::-1]
    threshold = np.pad(prefix[:, :-1], ((0, 0), (1, 0), (0, 0))) + future
    # Flatten the sorted target rows into disjoint integer intervals.
    start = np.arange(len(cost)) * (2 * TILE + 1)
    table = (target + start[:, None]).ravel()
    inverse = np.searchsorted(table, threshold + start[:, None, None], side="right")
    inverse -= TILE * np.arange(len(cost))[:, None, None]
    depth = (np.arange(1, TILE + 1)[None, :, None] - inverse).max(axis=(1, 2))
    return np.maximum(depth, 1), target


def retire(cost, depth):
    """Start a group after its own predecessor and its slot release."""
    stages, size, groups = cost.shape
    last = np.zeros((stages, groups), dtype=np.int32)
    result = np.zeros((stages, size + 1), dtype=np.int32)
    rows = np.arange(stages)
    for i in range(1, size + 1):
        ready = result[rows, np.maximum(0, i - depth)]
        last = np.maximum(last, ready[:, None]) + cost[:, i - 1]
        result[:, i] = last.max(axis=1)
    return result[:, 1:]


def verify_depth(cost):
    depth, target = prefix_depth(cost)
    assert np.array_equal(retire(cost, depth), target)
    misses = (retire(cost, np.maximum(1, depth - 1)) > target).any(axis=1)
    assert np.array_equal(misses, depth > 1)
    return depth, target[:, -1]


def examples():
    trace = np.array([[[1, 2], [2, 1]] * 32, [[1, 2]] * 32 + [[2, 1]] * 32])
    depth, ideal = verify_depth(trace)
    assert depth.tolist() == [2, 17] and ideal.tolist() == [96, 96]
    actual = retire(trace, 2)[:, -1].tolist()
    assert actual == [96, 126]
    return dict(depth=depth.tolist(), ideal=ideal.tolist(), at_two=actual)


def port(labels):
    """Count earliest ordered commits, including late corrections."""
    m, side, written = np.zeros((3, len(labels)), dtype=np.int32)
    for e in labels.T:
        seen = e >= 0
        m += seen
        end = np.maximum(m, side) + e
        send = (e > 0) & (end <= m + baseline.LIMIT)
        m += (e > 0) & ~send
        side = np.where(send, end, side)
        ready = np.where(send, side, m)
        written = np.where(seen, np.maximum(written + 1, ready), written)
    join = np.maximum(m, side)
    assert (join <= written).all() and (written <= m + baseline.LIMIT).all()
    return m, join, written


def grouped(codes, kernels, reference, groups, striped):
    """Check all shifted digits and the resulting partial projections."""
    order = torch.arange(64)
    if striped:
        order = order.reshape(-1, groups).T.flatten()
    width = 64 // groups
    vectors = codes.view(64, 9, -1)[order].view(groups, width, 9, -1)
    values = vectors.permute(2, 3, 0, 1).contiguous().short()
    peak = values.amax(dim=3)
    even = (values & 1).amax(dim=3) == 0
    four = (values & 3).amax(dim=3) == 0
    shift = torch.where(four, 2, even.long())
    single = (peak <= 3) | ((peak <= 6) & even) | four
    shift.masked_fill_(~single, 0)
    first = (values >> shift[..., None]) & 3
    second = (values >> 2).masked_fill(single[..., None], 0)
    recovered = (first << shift[..., None]) + 4 * second
    assert torch.equal(values, recovered)

    weights = kernels.view(64, 64, 9)[:, order].reshape(64, groups, width, 9)
    weights = weights.permute(3, 1, 2, 0)
    parts = recovered.transpose(1, 2).float() @ weights
    assert parts.abs().max() <= 7 * 15 * width
    assert torch.equal(parts.sum(dim=(0, 1)).T, reference)
    duration = 2 - single.short()
    live = peak.amax(dim=2) != 0
    duration.masked_fill_(~live[..., None], 0)
    count = duration.reshape(-1, TILE, groups).numpy()
    empty = (peak == 0) & live[..., None]
    active_work = (duration - empty.short()).reshape(-1, TILE * groups).sum(dim=1)
    # The bypass creates neither work nor a retirement dependency.
    order = np.argsort(count[:, :, 0] == 0, axis=1, kind="stable")
    packed = np.take_along_axis(count, order[..., None], axis=1)
    depth, ideal = verify_depth(packed)
    h = 16 // groups
    finish = retire(packed, h)[:, -1]
    assert (finish >= ideal).all()
    charge = finish + (groups.bit_length() - 1) + 1
    return dict(raw=finish, charged=np.maximum(72, charge),
                unlimited=np.maximum(72, ideal), free=ideal,
                work=active_work.numpy() * width,
                meets=(depth <= h), prefix_depth=depth)


def account(labels, sites, kernels, dots):
    sequence = labels.reshape(-1, TILE).numpy()
    main, join, written = port(sequence)
    column = np.maximum(72, written + 3)
    metrics = dict(taps=np.ones_like(main), main=main, causal=join, drain=join - main,
                   port_tail=written - join, column=column,
                   wide=np.maximum(72, (sequence >= 0).sum(axis=1) + 1))
    choices = []
    for groups in (4, 8):
        for striped in (False, True):
            item = grouped(sites, kernels, dots, groups, striped)
            name = f"g{groups}_" + ("striped" if striped else "adjacent")
            for key, value in item.items():
                metrics[f"{name}_{key}"] = value
            choices.append(item)
    for key in ("charged", "unlimited", "free", "work"):
        metrics[f"oracle_{key}"] = np.minimum.reduce([item[key] for item in choices])
    metrics["ideal_lower"] = np.maximum(72, (metrics["oracle_work"] + 67) // 68)
    metrics["local_loses"] = column > metrics["oracle_charged"]
    metrics["local_ties"] = column == metrics["oracle_charged"]
    metrics["together"] = np.minimum(column, metrics["oracle_charged"])
    totals = {key: int(value.sum()) for key, value in metrics.items()}
    totals["common"] = 72 + sites.size(1)
    return totals


class Replay(baseline.Projection):
    def forward(self, x):
        assert x.min() >= 0
        sites = source.columns(x)
        peak = sites.amax(dim=0).double()
        step = 2.0 ** torch.ceil(torch.log2((peak / 15).clamp_min(2.0 ** -120))).float()
        codes = (sites / step).round()
        labels, _, dots = baseline.labels_and_products(codes, self.kernels)
        self.label_digest = baseline.digest(labels.to(torch.int8))
        self.stats = account(labels, codes, self.kernels, dots)
        return ((dots * self.step) * step + self.bias).view_as(x)


@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    root = baseline.ROOT
    for name in source.HELD_OUT.split() + ["taesd.py"] + [
        f"{model}_{part}.pth" for model in ("taesd", "taesdxl") for part in ("encoder", "decoder")
    ]:
        expected = json.loads(baseline.REFERENCE.read_text())[name]
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == expected
    sys.path.insert(0, str(root.resolve()))
    from taesd import TAESD, Block

    out = Path("out")
    out.mkdir(exist_ok=True)
    (out / "controls.json").write_text(json.dumps(examples(), indent=2) + "\n")
    for name in ("taesd", "taesdxl"):
        inputs = json.loads((OLD / f"{name}.json").read_text())["cases"]
        model = TAESD(str(root / f"{name}_encoder.pth"), str(root / f"{name}_decoder.pth")).eval()
        layers = []
        for block in model.decoder:
            if isinstance(block, Block):
                for i in (2, 4):
                    block.conv[i] = Replay(block.conv[i])
                    layers.append(block.conv[i])
        assert len(layers) == 20
        results, total = {}, Counter()
        for file in source.HELD_OUT.split():
            decoded = model.decoder(model.encoder(source.image(root / file)))
            terminal = baseline.digest(decoded)
            assert terminal == inputs[file]["rgb_sha256"]
            case = Counter()
            for layer, old in zip(layers, inputs[file]["layers"], strict=True):
                assert layer.label_digest == old["label_sha256"]
                for key in ("taps", "causal", "drain"):
                    assert layer.stats[key] == old["counts"][key]
                case.update(layer.stats)
            total.update(case)
            results[file] = dict(totals=dict(case), rgb_sha256=terminal,
                                 layers=[layer.stats for layer in layers])
            print(name, file, case["column"], case["oracle_charged"], flush=True)
        for key in ("column", "wide", "oracle_charged", "oracle_unlimited", "ideal_lower", "together"):
            total[key + "_all"] = total[key] + total["common"]
        total["pooled_work_floor"] = (total["oracle_work"] + 67) // 68
        (out / f"{name}.json").write_text(json.dumps(dict(totals=dict(total), cases=results),
                                                      indent=2) + "\n")


if __name__ == "__main__":
    run()
