"""Transfer the 128-pixel calibration recipe to native Kodak photographs."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

from pbqp_decoder import CALIBRATION, inputs
from pbqp_filter_runtime import configure
from pbqp_packet import DOMAINS, SIZE, load_packet
from pbqp_packet_eval import calibrate, native_reader
from pbqp_quartet_quality import structure
from pbqp_signed import comparison
from pbqp_target import Policy


# Fixed before reading Kodak outcomes. Refit once per recipe and reuse
# the identical file at both sizes. All formats receive both treatments.
POLICIES = (("skip", True, False), ("center", True, True))


def scores(net, plans, files, resize):
    rows = {k:dict(source=[], deviation=[], ssim=[]) for k in ("fp32", *plans)}
    for path in files:
        if resize:
            batch = inputs(path.parent, path.name)
        else:
            with Image.open(path) as image:
                assert sorted(image.size) == [512, 768]
                rgb = torch.from_numpy(np.array(image.convert("RGB")))
                batch = rgb.permute(2, 0, 1).unsqueeze(0).float()/255
        batch = batch.contiguous(memory_format=torch.channels_last)
        latent = net.encoder(batch)
        ref = net.decoder(latent).clamp(0, 1)
        for key, row in rows.items():
            value = ref if key == "fp32" else plans[key](latent).clamp(0, 1)
            assert torch.isfinite(value).all() and value.shape == batch.shape
            row["source"].append(float((value-batch).double().square().mean()))
            row["deviation"].append(float((value-ref).double().square().mean()))
            row["ssim"].append(float(structure(value, batch).item()))
    for key, row in rows.items():
        row["means"] = {metric:float(np.mean(values)) for metric, values in row.items()}
        for metric in ("source", "deviation"):
            row[metric+"_vs"] = {other:comparison(row[metric], entry[metric])
                                 for other, entry in rows.items()
                                 if key != other and (metric == "source" or other != "fp32")}
        print(resize, key, row["means"], flush=True)
    return rows


@torch.inference_mode()
def main(models, root, images, dest, name):
    known = json.loads((root/"2026-12-27-pbqp-sat/capture/manifest.json").read_text())
    for path in models.iterdir():
        if path.is_file():
            assert hashlib.sha256(path.read_bytes()).hexdigest() == known[path.name]
    sys.path.insert(0, str(models.resolve()))
    import taesd

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    dest.mkdir(exist_ok=True)
    net = taesd.TAESD(str(models/f"{name}_encoder.pth"), str(models/f"{name}_decoder.pth")).eval()
    z = net.encoder(inputs(models, CALIBRATION))
    factory = native_reader(configure("packet"))
    plans, details = {}, {}
    for domain in DOMAINS:
        for mode, correct, center in POLICIES:
            tag = f"{domain}_{mode}"
            policy = Policy(correct, center)
            packets, rows, expected = calibrate(net, z, taesd.Block, domain, 6, policy)
            path = dest/(tag+".bin")
            policy.write(path, name, domain, net.decoder, taesd.Block, packets)
            assert path.stat().st_size == SIZE
            assert torch.equal(load_packet(path, taesd, name)(z), expected)
            details[tag] = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                bytes=SIZE, layers=len(rows))
            plans[tag] = load_packet(path, taesd, name, factory)
            print("ready", tag, flush=True)
    (dest/"files.json").write_text(json.dumps(details, indent=2)+"\n")
    for model in (net.encoder, net.decoder, *plans.values()):
        model.to(memory_format=torch.channels_last)
    files = sorted(images.glob("kodim*.png"))
    assert len(files) == 24
    for resize in (True, False):
        report = scores(net, plans, files, resize)
        output = "cropped.json" if resize else "native.json"
        (dest/output).write_text(json.dumps(report)+"\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:5]), sys.argv[5])
