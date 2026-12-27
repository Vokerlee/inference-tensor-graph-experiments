"""Fixed-payload activation selection on two pretrained image decoders."""

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

CALIBRATION = "aloeL.jpg apple.jpg basketball1.png box.png building.jpg butterfly.jpg fruits.jpg graf1.png"
HELD_OUT = "baboon.jpg board.jpg smarties.png cards.png home.jpg leuvenA.jpg messi5.jpg orange.jpg rubberwhale1.png squirrel_cls.jpg"
N = 10
ANCHOR = (0,) * N


def inputs(root, names):
    images = []
    for name in names.split():
        with Image.open(root / name) as image:
            crop = ImageOps.fit(image.convert("RGB"), (128, 128), Image.Resampling.BICUBIC)
            images.append(torch.from_numpy(np.array(crop)).permute(2, 0, 1))
    return torch.stack(images).float().div(255)


def quantizer(bits, signed):
    def apply(module, args):
        x, = args
        if not signed:
            assert x.amin() >= 0
        levels = 2 ** (bits - int(signed)) - 1
        peak = x.abs().amax(dim=(1, 2, 3), keepdim=True)
        scale = torch.where(peak > 0, peak / levels, 1.0)
        return (torch.round(x / scale).clamp(-levels if signed else 0, levels) * scale,)
    return apply


class Decoder:
    def __init__(self, model, batch, block_type):
        self.model = model
        self.latent = model.encoder(batch)
        self.blocks = [b for b in model.decoder if isinstance(b, block_type)]
        assert len(self.blocks) == N
        self.reference = model.decoder(self.latent).clamp(0, 1)

    def error(self, plan, exceptional):
        handles = []
        try:
            for block, index in zip(self.blocks, plan, strict=True):
                for i, layer in enumerate(block.conv[::2]):
                    bits = exceptional if i == index else 12 - exceptional
                    handles.append(layer.register_forward_pre_hook(quantizer(bits, i == 0)))
            out = self.model.decoder(self.latent).clamp(0, 1)
            return (out - self.reference).flatten(1).double()
        finally:
            for handle in handles:
                handle.remove()


def changes(plan, size):
    for sites in itertools.combinations(range(N), size):
        for choices in itertools.product(range(3), repeat=size):
            if all(plan[i] != value for i, value in zip(sites, choices)):
                proposal = list(plan)
                for i, value in zip(sites, choices):
                    proposal[i] = value
                yield tuple(proposal)


def fit(calibration, bits):
    base = calibration.error(ANCHOR, bits)
    responses = [base.flatten()]
    for plan in changes(ANCHOR, 1):
        responses.append((calibration.error(plan, bits) - base).flatten())
    table = torch.stack(responses)
    gram = (table @ table.T / base.numel()).numpy()
    assert gram.shape == (21, 21)
    return gram


def prediction(gram, plan, pairs=True):
    ids = [2 * i + a for i, a in enumerate(plan) if a]
    score = gram[0, 0] + sum(gram[j, j] + 2 * gram[0, j] for j in ids)
    if pairs:
        score += sum(2 * gram[j, k] for j, k in itertools.combinations(ids, 2))
    return float(score)


def full_search(gram):
    plans = np.array(list(itertools.product(range(3), repeat=N)))
    flags = np.column_stack([np.ones(len(plans))] +
                            [plans[:, i] == a for i in range(N) for a in (1, 2)])
    scores = ((flags @ gram) * flags).sum(axis=1)
    best = tuple(plans[scores.argmin()].tolist())
    assert np.isclose(prediction(gram, best), scores.min(), atol=1e-14, rtol=1e-10)
    return best


def refine(gram, start):
    current = start
    trace = []
    while True:
        candidates = [p for k in (1, 2) for p in changes(current, k)]
        best = min(candidates, key=lambda p: prediction(gram, p))
        if prediction(gram, best) >= prediction(gram, current):
            return current, trace
        trace.append(sum(a != b for a, b in zip(best, current)))
        current = best


def coordinate_search(calibration, bits):
    plan = ANCHOR
    cost = calibration.error(plan, bits).square().mean().item()
    for i in range(N):
        options = [(cost, plan)]
        for a in range(1, 3):
            alternative = plan[:i] + (a,) + plan[i+1:]
            loss = calibration.error(alternative, bits).square().mean().item()
            options.append((loss, alternative))
        cost, plan = min(options)
    return plan


def run(calibration, held_out, bits):
    gram = fit(calibration, bits)
    independent = tuple(min(range(3), key=lambda a: prediction(
        gram, ANCHOR[:i] + (a,) + ANCHOR[i+1:], False)) for i in range(N))
    refined, trace = refine(gram, independent)
    plans = {f"fixed{i}": (i,) * N for i in range(3)}
    plans.update(independent=independent, refined=refined, exact=full_search(gram),
                 direct=coordinate_search(calibration, bits))
    scores = {}
    for name, plan in plans.items():
        errors = held_out.error(plan, bits).square().mean(dim=1)
        scores[name] = dict(plan=plan, estimate=prediction(gram, plan),
                            calibration=calibration.error(plan, bits).square().mean().item(),
                            mse=errors.mean().item(), images=errors.tolist())
    return dict(scores=scores, steps=trace, gram=gram.tolist())


@torch.inference_mode()
def main(root, out):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    sys.path.insert(0, str(root.resolve()))
    from taesd import TAESD, Block

    out.mkdir(exist_ok=True)
    for name in ("taesd", "taesdxl"):
        model = TAESD(str(root / f"{name}_encoder.pth"),
                      str(root / f"{name}_decoder.pth")).eval()
        calibration = Decoder(model, inputs(root, CALIBRATION), Block)
        held_out = Decoder(model, inputs(root, HELD_OUT), Block)
        results = {str(b): run(calibration, held_out, b) for b in (8, 4)}
        for b in (4, 8):
            results[f"uniform{b}"] = held_out.error((-1,) * N, 12 - b).square().mean().item()
        (out / f"{name}.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
