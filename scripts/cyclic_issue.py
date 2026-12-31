"""Replay a two-slot cyclic issue schedule and a zero-skipping fixed-lane floor."""

from collections import Counter
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

import grouped_digits as previous

baseline = previous.baseline
source = previous.source
REFERENCE = Path("reports/statistics/2026-12-31-grouped-digits")


@lru_cache(maxsize=65536)
def assignment(mask):
    """Match the first eight tasks, temporarily extending a short request."""
    tasks = [i for i in range(16) if mask >> i & 1][:8]
    extra = [i for i in range(16) if not mask >> i & 1][:8 - len(tasks)]
    order = sorted(tasks + extra)
    offset = max(task // 2 - i for i, task in enumerate(order))
    lanes = 0
    table = [0] * 8
    for i, task in enumerate(order):
        lane = (i + offset) % 8
        assert (lane - task // 2) % 8 < 5
        if task in tasks:
            lanes |= 1 << lane
            table[lane] = 1 << task
    assert lanes.bit_count() == len(tasks)
    return lanes, table


@lru_cache(maxsize=65536)
def pair(short, size, long):
    used = assignment(short)[0]
    assert used.bit_count() <= size < 8 < long.bit_count()
    while used.bit_count() < size:
        used |= used + 1
    full, tasks = assignment(long)
    assert full == 255
    issued = sum(tasks[i] for i in range(8) if not used >> i & 1)
    assert issued & long == issued and issued.bit_count() == 8 - size
    return long ^ issued


def schedule(rows):
    jobs = [mask for mask in rows if mask]
    work = sum(mask.bit_count() for mask in jobs)
    ticks = max(len(jobs), (work + 7) // 8)
    pad = ticks * 8 - work
    small, large, exact = [], [], []
    for mask in jobs + [0] * (ticks - len(jobs)):
        count = mask.bit_count()
        idle = min(pad, max(0, 8 - count))
        pad -= idle
        size = count + idle
        if size < 8:
            small.append((mask, size))
        elif size > 8:
            large.append(mask)
        else:
            exact.append(mask)
    assert not pad
    steps = 0
    while small or large or exact:
        # A reinserted record is taken first from the back of its list.
        if exact:
            assignment(exact.pop())
        else:
            mask, size = small.pop()
            remainder = pair(mask, size, large.pop())
            count = remainder.bit_count()
            if count == 8:
                exact.append(remainder)
            elif count < 8:
                small.append((remainder, count))
            else:
                large.append(remainder)
        steps += 1
    assert steps == ticks <= 128
    return steps


def demands(codes, groups, striped):
    order = torch.arange(64)
    if striped:
        order = order.reshape(-1, groups).T.flatten()
    rows = codes.view(64, 9, -1)[order].view(groups, 64 // groups, 9, -1).short()
    peak = rows.amax(dim=1)
    one = (peak <= 3) | ((peak <= 6) & ((rows & 1).amax(dim=1) == 0))
    one |= (rows & 3).amax(dim=1) == 0
    counts = (2 - one.short()).masked_fill(peak == 0, 0)
    return counts.reshape(groups, -1, 64).numpy()


def costs(codes):
    floors = {}
    totals = {}
    for groups in (4, 8):
        for striped in (False, True):
            counts = demands(codes, groups, striped)
            name = f"g{groups}_" + ("striped" if striped else "adjacent")
            totals[name + "_work"] = int(counts.sum()) * (64 // groups)
            floors[name] = np.maximum(72, counts.sum(axis=2).max(axis=0))
            totals[name + "_floor"] = int(floors[name].sum())
            if groups == 8 and not striped:
                masks = sum(((1 << counts[j].astype(np.int32)) - 1) << (2 * j)
                            for j in range(8))
                ticks = np.array([schedule(row) for row in masks.tolist()])
                assert np.array_equal(ticks, np.maximum((counts.sum(axis=0) > 0).sum(axis=1),
                                                        (counts.sum(axis=(0, 2)) + 7) // 8))
    floor = np.minimum.reduce(list(floors.values()))
    service = np.maximum(72, ticks)
    totals.update(taps=len(floor), fixed_floor=int(floor.sum()), service=int(service.sum()),
                  charged=int(service.sum()) + 216 + 6 * len(floor),
                  shortfall=int((service + 6 > floor).sum()))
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
        self.stats = costs(codes)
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
    for name in ("taesd", "taesdxl"):
        inputs = json.loads((REFERENCE / f"{name}.json").read_text())["cases"]
        ordered = Path("reports/statistics/2026-12-31-ordered-repair")
        checks = json.loads((ordered / f"{name}.json").read_text())["cases"]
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
            print(name, file, terminal, inputs[file]["rgb_sha256"], flush=True)
            assert terminal == inputs[file]["rgb_sha256"]
            case = Counter()
            for layer, old, ref in zip(layers, inputs[file]["layers"], checks[file]["layers"], strict=True):
                assert layer.label_digest == ref["label_sha256"]
                for key, value in layer.stats.items():
                    if key == "taps" or key.endswith("_work"):
                        assert value == old[key]
                case.update(layer.stats)
                case.update(common=old["common"], column=old["column"], native=old["wide"])
            total.update(case)
            results[file] = dict(totals=dict(case), rgb_sha256=terminal,
                                 layers=[layer.stats for layer in layers])
            print(name, file, case["charged"], case["fixed_floor"], flush=True)
        for key in ("column", "fixed_floor", "charged", "native"):
            total[key + "_all"] = total[key] + total["common"]
        (out / f"{name}.json").write_text(json.dumps(dict(totals=dict(total), cases=results),
                                                      indent=2) + "\n")


if __name__ == "__main__":
    run()
