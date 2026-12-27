"""Change the expansion point, keep the final A8/A8/A4 payload fixed."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from pbqp_decoder import CALIBRATION, Decoder, N, inputs

TEST = ("astronaut.png camera.png chelsea.png coffee.png coins.png grass.png "
        "gravel.png hubble_deep_field.jpg moon.png motorcycle_left.png rocket.jpg retina.jpg")
FULL = (-1,) * N


def evaluate(decoder, plan):
    return decoder.error(plan, 4).square().mean(dim=1)


def calibrate(decoder):
    baseline = decoder.error(FULL, 4)
    vectors = [baseline.flatten()]
    for i in range(N):
        for a in range(3):
            plan = FULL[:i] + (a,) + FULL[i+1:]
            vectors.append((decoder.error(plan, 4) - baseline).flatten())
    table = torch.stack(vectors)
    return (table @ table.T / baseline.numel()).numpy()


def solve(gram):
    codes = np.indices((3,) * N).reshape(N, -1).T
    design = np.column_stack([np.ones(len(codes))] +
                             [codes[:, i] == a for i in range(N) for a in range(3)])
    scores = ((design @ gram) * design).sum(axis=1)
    diagonal = np.diag(gram)[1:] + 2 * gram[0, 1:]
    independent = tuple(diagonal.reshape(N, 3).argmin(axis=1).tolist())
    exact = tuple(codes[scores.argmin()].tolist())
    return independent, exact


def greedy(decoder):
    """Three constant plans, then two alternatives at each site, in order."""
    seen = {}

    def objective(x):
        if x not in seen:
            seen[x] = evaluate(decoder, x).mean().item()
        return seen[x]

    plan = min(((k,) * N for k in range(3)), key=objective)
    for i in range(N):
        plan = min((plan[:i] + (a,) + plan[i+1:] for a in range(3)), key=objective)
    return plan, len(seen)


def pilot(model, root, block):
    calibration = Decoder(model, inputs(root, CALIBRATION), block)
    gram = calibrate(calibration)
    independent, joint = solve(gram)
    direct, count = greedy(calibration)
    plans = {"independent": independent, "joint": joint, "direct": direct,
             "last": (2,) * N, "middle": (1,) * N, "first": (0,) * N}
    test = Decoder(model, inputs(root, TEST), block)
    scores = {}
    for key, plan in plans.items():
        ids = [0] + [1 + 3*i + a for i, a in enumerate(plan)]
        errors = evaluate(test, plan)
        scores[key] = dict(plan=plan, estimate=float(gram[np.ix_(ids, ids)].sum()),
                           calibration=evaluate(calibration, plan).mean().item(),
                           images=errors.tolist(), mse=errors.mean().item())
    return dict(scores=scores, gram=gram.tolist(), direct_evaluations=count)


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
        results = pilot(model, root, Block)
        (out / f"{name}.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
