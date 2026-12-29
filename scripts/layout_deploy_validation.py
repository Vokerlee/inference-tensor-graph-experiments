"""Run frozen dispatch policies on the validation split or reserved training images.

The protected study uses the first 500 training filenames per class after
the previous 210. This is a holdout for policy assessment, not for the
network's original pretraining. All 24-profile whole-block policies use
the same activation test and the original frozen kernel prices.
"""
import argparse
from collections import Counter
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
from layout_feedback_table import compile_study
from layout_guard_images import TARGETS, samples, validate_targets
from layout_protect import study as protected_tables
from layout_veto_images import OUT, bench, pick
from pbqp_axis_runtime import SHA, AxisGraph


def reserved(images):
    calibration, _ = pick(images)
    ranks = Counter()
    heldout = []
    for i in sorted(range(len(images)), key=lambda j: str(images._samples[j][0])):
        path, y = images._samples[i]
        wnid = images.wnids[y]
        ranks[wnid] += 1
        if 210 < ranks[wnid] <= 710:
            heldout.append((i, TARGETS[wnid], Path(path).name))
    assert len(heldout) == 5000 and len(ranks) == 10
    random.Random(2941).shuffle(heldout)
    return calibration, heldout


PROTECTED = {"protected": 2, "protected-one": 1}


def controllers(study):
    if study in PROTECTED:
        threads = PROTECTED[study]
        game, _, programs_for_study = protected_tables(threads)
        return threads, game, programs_for_study
    if study == "feedback":
        # Identical local kernels up to the first changed mask. No votes
        # are replayed in this comparison. Both sides see their own tensors.
        game, _, full = compile_study()
        primary_game, _, primary = compile_study(scope="primary")
        assert primary_game == game
        _, _, mixed = compile_study(mode="mixed")
        assert mixed["feedback"] == mixed["fixed"]
        return 2, game, {scope+"_block_"+k: v
                         for scope, rows in (("full", full), ("primary", primary))
                         for k, v in rows.items()}
    threads, game, tables = list(programs())[1]
    assert threads == 2
    requested = ("full_block_fixed", "full_block_safe",
                 "full_mixed_fixed", "full_mixed_safe", "primary_mixed_fixed")
    return threads, game, {key: tables[key] for key in requested}


@torch.inference_mode()
def main(study):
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
    if study in PROTECTED:
        calibration, order = reserved(training)
        both, warm = training, calibration
    else:
        images = Imagenette("pictures", "val", "320px", transform=transform)
        calibration, order = list(samples(training)), list(samples(images))
        assert len(calibration) == 100 and len(order) == 3925
        random.Random(777).shuffle(order)
        both = torch.utils.data.ConcatDataset([images, training])
        warm = [(len(images)+i, y, name) for i, y, name in calibration]
    source = json.loads((ROOT/"labeled"/"training.json").read_bytes())
    assert source["classes"] == TARGETS and source["sha256"] == SHA
    assert [entry[1:] for entry in source["calibration"]] == [list(t[1:]) for t in calibration]
    if study not in PROTECTED:
        assert source["validation"] == [[name, images.wnids[images._samples[i][1]]]
                                         for i, _, name in order]
    levels = [sorted(col)[74] for col in zip(*source["statistics"], strict=True)]
    (OUT/"heldout.json").write_text(json.dumps(order, indent=2)+"\n")
    threads, game, bundle = controllers(study)
    bench(graph, levels, both, warm, order, threads, game, bundle)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=("matched", "feedback", *PROTECTED), default="matched")
    main(parser.parse_args().study)
