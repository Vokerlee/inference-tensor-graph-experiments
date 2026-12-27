"""Choose an already fitted preview file from unlabeled decoder inputs."""

import argparse
import hashlib
import json
from math import fsum
from pathlib import Path
import time

import numpy as np
import torch

from pbqp_preview import architecture, read_native


@torch.inference_mode()
def rank(reference, candidates, batch):
    """Minimize clipped output distortion relative to the original decoder."""
    if batch.ndim != 4 or batch.shape[1:] != (16, 64, 64) or len(batch) == 0:
        raise ValueError("use a non-empty batch of 16 by 64 by 64 latents")
    if batch.dtype not in (torch.float16, torch.float32) or not torch.isfinite(batch).all():
        raise ValueError("use finite FP16 or FP32 latents")
    if not candidates:
        raise ValueError("provide at least one fitted file")
    scores = {key: [] for key in candidates}
    start = time.perf_counter_ns()
    for z in batch.split(1):
        z = z.float().contiguous(memory_format=torch.channels_last)
        target = reference(z).clamp(0, 1)
        for key, reader in candidates.items():
            error = (reader(z).clamp(0, 1)-target).double().square().mean().item()
            if not np.isfinite(error):
                raise ValueError("nonfinite decoder output")
            scores[key].append(error)
    picked = min(scores, key=lambda k: fsum(scores[k]))
    return dict(picked=picked, deviations=scores, elapsed_ns=time.perf_counter_ns()-start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("taef1", "taesd3"), required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--latents", type=Path, required=True)
    parser.add_argument("--native-library", type=Path, required=True)
    parser.add_argument("--threads", type=int, choices=range(1, 5), default=4)
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    arch = architecture(args.inputs, args.model, decoder_only=True)
    weights = args.inputs / (args.model + "_decoder.pth")
    reference = arch.TAESD(None, str(weights)).eval().decoder.to(memory_format=torch.channels_last)
    readers = {str(f): read_native(f, arch, args.model, args.native_library) for f in args.files}
    batch = torch.from_numpy(np.load(args.latents, allow_pickle=False))
    result = rank(reference, readers, batch)
    result["sha256"] = hashlib.sha256(Path(result["picked"]).read_bytes()).hexdigest()
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
