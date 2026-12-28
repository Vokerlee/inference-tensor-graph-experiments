"""Evaluate the two frozen 24-profile policies on the complete validation set.

Same images as the earlier comparison of different controllers. The
first application evidence used two disjoint subsets of the train split.
There is no threshold selection or kernel remeasurement in this run.
"""
from hashlib import sha256
import json
from pathlib import Path
import random

import torch
from torchvision.datasets import Imagenette
from torchvision.transforms import InterpolationMode
from torchvision.transforms._presets import ImageClassification

from layout_advice_test import ROOT
from layout_deploy import programs
from layout_guard_images import TARGETS, samples, validate_targets
from layout_veto_images import OUT, bench
from pbqp_axis_runtime import SHA, AxisGraph


@torch.inference_mode()
def main():
    validate_targets()
    OUT.mkdir(exist_ok=True)
    torch.manual_seed(173)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.quantized.engine = "fbgemm"
    path = Path("resmlp.bin")
    assert sha256(path.read_bytes()).hexdigest() == SHA
    graph = AxisGraph(torch.load(path, weights_only=True, map_location="cpu"))
    transform = ImageClassification(crop_size=224, resize_size=256,
                                    interpolation=InterpolationMode.BICUBIC)
    training = Imagenette("pictures", "train", "320px", download=True, transform=transform)
    images = Imagenette("pictures", "val", "320px", transform=transform)
    calibration, order = list(samples(training)), list(samples(images))
    assert len(calibration) == 100 and len(order) == 3925
    random.Random(777).shuffle(order)
    source = json.loads((ROOT/"labeled"/"training.json").read_bytes())
    assert source["classes"] == TARGETS and source["sha256"] == SHA
    assert [entry[1:] for entry in source["calibration"]] == [list(t[1:]) for t in calibration]
    assert source["validation"] == [[name, images.wnids[images._samples[i][1]]]
                                     for i, _, name in order]
    levels = [sorted(col)[74] for col in zip(*source["statistics"], strict=True)]
    (OUT/"heldout.json").write_text(json.dumps(order, indent=2)+"\n")
    threads, game, tables = list(programs())[1]
    assert threads == 2
    requested = ("full_block_fixed", "full_block_safe",
                 "full_mixed_fixed", "full_mixed_safe", "primary_mixed_fixed")
    bundle = {key: tables[key] for key in requested}
    # The benchmark warms on the first six items from its calibration
    # argument. Offset their indices into the appended training split.
    both = torch.utils.data.ConcatDataset([images, training])
    warm = [(len(images)+i, y, name) for i, y, name in calibration]
    bench(graph, levels, both, warm, order, threads, game, bundle)


if __name__ == "__main__":
    main()
