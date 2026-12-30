"""Context precision in RAFT-Stereo under one common-state update bound."""

from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import zipfile

import numpy as np
from PIL import Image
import torch

LIMIT = 1 / 24
WIDTH = 64
MODES = ("reference", "separate", "joint", "chord", "fixed4", "fixed8", "static", "budget")
SCENES = ("Art", "Books", "Dolls", "Laundry", "Moebius", "Reindeer")
ROOT = Path("inputs")
OUT = Path("out")


def joint(a, b):
    """Twice the largest change of a product of sigmoids."""
    high, low = np.maximum(a, b), np.minimum(a, b)
    result = 2 * np.tanh(high / 4)
    mask = high < 2 * low
    x, y = high[mask], low[mask]
    result[mask] = 2 * np.expm1((x + y) / 3)**3 / (np.expm1(x) * np.expm1(y))
    return result


def group(x):
    channels = x.size(1)
    flat = x.contiguous().numpy().reshape(channels, -1)
    return np.pad(flat, ((0, 0), (0, -flat.shape[1] % WIDTH)), mode="edge").reshape(-1, WIDTH)


def restore(x, shape):
    _, channels, height, width = shape
    return torch.from_numpy(x.reshape(channels, -1)[:, :height * width].copy()).view(shape)


def encode(x, low, high, width):
    """Pack every group by planes, then consume the emitted byte stream."""
    span = high.astype(float) - low
    low = low.astype(float)
    bins = 1 << width
    norm = (x - low[:, None]) / np.where(span == 0, 1, span)[:, None]
    codes = np.minimum((norm * bins[:, None]).astype(np.int32), bins[:, None] - 1)
    assert (codes >= 0).all()
    powers = np.arange(12)
    planes = powers[None, :] < width[:, None]
    bits = ((codes[:, None, :] >> powers[None, :, None]) & 1).astype(np.uint8)
    payload = np.packbits(bits[planes], axis=1, bitorder="little")
    assert payload.nbytes * 8 == int(width.sum()) * WIDTH
    emitted = np.zeros_like(bits)
    emitted[planes] = np.unpackbits(payload, axis=1, bitorder="little")
    received = (emitted.astype(np.int32) << powers[None, :, None]).sum(1)
    assert np.array_equal(received, codes)
    centres = low[:, None] + ((received + 0.5) / bins[:, None]) * span[:, None]
    return centres.astype(np.float32), payload.tobytes()


def range_error(low, high):
    # Allow for producing the final FP32 bin centre in FP64 arithmetic.
    span = high.astype(float) - low
    magnitude = np.maximum(abs(low), abs(high)).astype(float)
    return span[:, None] / (2 << np.arange(13)) + (1 + magnitude[:, None]) * 2.0**-22


def choices(limits):
    """Minimize total bits, then certificate, then update width."""
    count = limits.shape[1]
    fits = limits <= LIMIT
    assert fits.any(axis=0).all()
    key = BITS.sum(1)[:, None] + limits / 4
    return np.argmin(np.where(fits, key, np.inf), axis=0).reshape(count)


BITS = np.array([(k, l) for k in range(13) for l in range(13)], dtype=np.int32)


class Level:
    def __init__(self, tensor):
        self.raw = tuple(tensor.chunk(3, dim=1))
        z, _, q = self.raw
        self.z, self.q = group(z), group(q)
        self.lo_z, self.hi_z = self.z.min(1), self.z.max(1)
        self.lo_q, self.hi_q = self.q.min(1), self.q.max(1)
        da = range_error(self.lo_z, self.hi_z)
        db = 2 * range_error(self.lo_q, self.hi_q)
        a, b = da[:, BITS[:, 0]].T, db[:, BITS[:, 1]].T
        bound = joint(a, b)
        chord = np.maximum(a, b) / 2 + np.minimum(a, b) * (5 / 54)
        separate = 2 * (np.tanh(a / 4) + np.tanh(b / 4))
        assert np.isfinite(bound).all()
        assert (bound <= chord + 1e-12).all() and (bound <= separate + 1e-12).all()
        # One width pair for the entire level, with hindsight on all spans.
        static = choices(bound.max(axis=1, keepdims=True))[0]
        self.policies = {key: choices(value) for key, value in
                         (("joint", bound), ("separate", separate), ("chord", chord))}
        mean_cost = BITS[self.policies["joint"]].sum(1).mean() + 1
        worst = bound.max(1)
        budget = np.where(BITS.sum(1) <= mean_cost, worst, np.inf).argmin()
        for key, index in (("fixed4", 4 * 13 + 4), ("fixed8", 8 * 13 + 8),
                           ("static", static), ("budget", budget)):
            self.policies[key] = np.full(len(self.z), index, dtype=int)
        self.guarantees = {"joint": bound, "separate": separate, "chord": chord}
        self.worst = worst
        self.bound = bound
        self.shape = tuple(z.shape)
        self.count = z.numel()

    def replay(self, mode):
        if mode == "reference":
            self.info = dict(bytes=12 * self.count, calls=0, matched=[])
            return torch.cat(self.raw, 1)
        index = self.policies[mode]
        k, l = BITS[index].T
        z, zs = encode(self.z, self.lo_z, self.hi_z, k)
        q, qs = encode(self.q, self.lo_q, self.hi_q, l)
        a = np.abs(z.astype(float) - self.z)
        b = 2 * np.abs(q.astype(float) - self.q)
        self.local = restore(joint(a, b), self.shape)
        actual = self.local.max().item()
        group_bound = self.bound[index, np.arange(len(index))]
        assert actual <= group_bound.max() + 1e-10
        certified = self.guarantees.get(mode, self.bound)[index, np.arange(len(index))]
        if mode in ("joint", "separate", "static", "chord"):
            assert certified.max() <= LIMIT
        dynamic = mode in self.guarantees
        # The two payload streams are sequential. Two widths and a padding
        # allowance occupy one additional 64-bit header word when adaptive.
        meta = (24 if dynamic else 16) * len(index)
        pair = len(zs) + len(qs) + meta
        hist = Counter(f"{x}+{y}" for x, y in zip(k, l, strict=True))
        self.info = dict(bytes=pair + 4 * self.count, pair_bytes=pair, headers=meta,
                         payload_sha256=hashlib.sha256(zs + qs).hexdigest(),
                         widths=dict(sorted(hist.items())), bound=float(certified.max()),
                         joint_bound=float(group_bound.max()), actual_bound=actual,
                         failing_groups=int((group_bound > LIMIT).sum()),
                         calls=0, matched=[])
        return torch.cat((restore(z, self.shape), self.raw[1], restore(q, self.shape)), 1)


def model_and_padding():
    sys.path.insert(0, str(ROOT.resolve()))
    from core.raft_stereo import RAFTStereo
    from core.utils.utils import InputPadder

    args = SimpleNamespace(hidden_dims=[128] * 3, n_gru_layers=2,
                           shared_backbone=True, context_norm="batch", n_downsample=3,
                           mixed_precision=False, corr_implementation="reg",
                           corr_levels=4, corr_radius=4, slow_fast_gru=True)
    model = RAFTStereo(args)
    raw = torch.load(ROOT / "realtime.pth", map_location="cpu", weights_only=True)
    state = {key.removeprefix("module."): value for key, value in raw.items()}
    model.load_state_dict(state, strict=True)
    return model.eval(), InputPadder


def hooks(model, levels, mode):
    def projector(i):
        def replace(module, args, value):
            if mode == "reference":
                levels.append(Level(value))
            level = levels[i]
            assert torch.equal(torch.cat(level.raw, 1), value)
            return level.replay(mode)
        return replace

    def audit(i):
        def check(module, args, output):
            level = levels[i]
            level.info["calls"] += 1
            if mode == "reference":
                return
            # Reuse the current trajectory's state and dynamic features.
            # Direct forward avoids invoking the audit hook recursively.
            exact = module.forward(args[0], *level.raw, *args[4:])
            residual = (output - exact).abs()
            excess = (residual - level.local).max().item()
            assert excess <= 2e-6, (mode, i, excess)
            level.info["matched"].append([residual.max().item(), excess])
        return check

    handles = []
    units = (model.update_block.gru08, model.update_block.gru16)
    for i, (projection, unit) in enumerate(zip(model.context_zqr_convs, units, strict=True)):
        handles.append(projection.register_forward_hook(projector(i)))
        handles.append(unit.register_forward_hook(audit(i)))
    return handles


def read(archive, name, rgb=False):
    with Image.open(io.BytesIO(archive.read(name))) as image:
        if rgb:
            x = torch.from_numpy(np.array(image.convert("RGB"), dtype=np.float32))
            return x.permute(2, 0, 1).unsqueeze(0)
        return torch.from_numpy(np.array(image, dtype=np.float32)) / 3


def evaluate(model, pad_class, archive, name):
    left, right = (read(archive, f"{name}/view{i}.png", True) for i in (1, 5))
    truth = read(archive, f"{name}/disp1.png")
    valid = truth > 0
    padder = pad_class(left.shape, divis_by=32)
    left, right = padder.pad(left, right)
    levels = []
    results = {}
    for mode in MODES:
        handles = hooks(model, levels, mode)
        try:
            _, flow = model(left, right, iters=7, test_mode=True)
        finally:
            for handle in handles:
                handle.remove()
        disparity = -padder.unpad(flow)[0, 0]
        if mode == "reference":
            reference = disparity.clone()
        assert disparity.shape == truth.shape and torch.isfinite(disparity).all()
        assert [x.info["calls"] for x in levels] == [7, 14]
        error = (disparity - truth).abs()[valid]
        drift = (disparity - reference).abs()[valid]
        results[mode] = dict(mae=error.mean().item(),
                             bad1=(error > 1).float().mean().item(),
                             drift=drift.mean().item(), max_drift=drift.max().item(),
                             retained=sum(x.info["bytes"] for x in levels),
                             reads=sum(x.info["bytes"] * x.info["calls"] for x in levels),
                             levels=[x.info for x in levels])
        print(name, mode, results[mode]["mae"], results[mode]["retained"], flush=True)
    records = []
    for level in levels:
        records.append(dict(shape=level.shape, groups=len(level.z),
                            raw_source_bytes=4 * level.count,
                            pair_range_bytes=16 * len(level.z),
                            best_fixed_bounds=dict(zip(
                                (f"{a}+{b}" for a, b in BITS), level.worst.tolist(), strict=True))))
    return dict(valid=int(valid.sum()), shape=list(truth.shape),
                levels=records, modes=results)


def summarize(scenes):
    summary = {}
    for mode in MODES:
        runs = [r["modes"][mode] for r in scenes.values()]
        summary[mode] = {key: sum(r[key] for r in runs) / len(runs)
                         for key in ("mae", "bad1", "drift", "retained", "reads")}
        levels = [x for run in runs for x in run["levels"]]
        summary[mode].update(
            failing_groups=sum(x.get("failing_groups", 0) for x in levels),
            pair_bytes=sum(x.get("pair_bytes", 0) for x in levels) / len(runs),
            worst=max(x.get("joint_bound", 0) for x in levels),
            matched_max=max((item[0] for x in levels for item in x["matched"]), default=0),
            violation=max((item[1] for x in levels for item in x["matched"]), default=0))
    return summary


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    OUT.mkdir(exist_ok=True)
    hashes = {str(f): hashlib.sha256(f.read_bytes()).hexdigest()
              for f in sorted(ROOT.rglob("*")) if f.is_file()}
    model, padding = model_and_padding()
    scenes = {}
    with zipfile.ZipFile(ROOT / "middlebury.zip") as archive:
        actual = sorted(p.split("/")[0] for p in archive.namelist() if p.endswith("/disp1.png"))
        assert actual == list(SCENES)
        for name in SCENES:
            scenes[name] = evaluate(model, padding, archive, name)
    artifact = dict(hashes=hashes, limit=LIMIT, summary=summarize(scenes), scenes=scenes)
    (OUT / "stereo.json").write_text(json.dumps(artifact, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
