"""Run the standalone writer on real latent crops with no encoder or photo inputs."""

import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

from pbqp_cli_check import invoke
from pbqp_flux_columns import pair, subset
from pbqp_order_writer import write
from pbqp_preview import architecture


@torch.inference_mode()
def main(models, root, dest):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    dest = dest.resolve()
    dest.mkdir(exist_ok=True)
    name = "taef1"
    folder = dest/"standalone"
    folder.mkdir()
    for path in ("taesd.py", f"{name}_decoder.pth"):
        (folder/path).hardlink_to((models/path).resolve())
    table, _ = subset()
    data = [pair(table, i) for i in range(8)]
    pilot = json.loads((root/"2026-12-27-pbqp-alphabet"/"inputs.json").read_text())["pilot"]
    assert [row[2] for row in data] == pilot
    z = torch.cat([row[0] for row in data])
    crop = z[:, :, 24:40, 24:40].contiguous()
    np.save(folder/"batch.npy", z.numpy().astype(np.float16), allow_pickle=False)
    np.save(folder/"crops.npy", crop.numpy(), allow_pickle=False)
    example = pair(table, 8)[0]
    np.save(folder/"input.npy", example.numpy(), allow_pickle=False)
    arch = architecture(folder, name, decoder_only=True)
    net = arch.TAESD(None, str(folder/f"{name}_decoder.pth")).eval()
    records = {}
    for method in ("exact", "pairs", "descent"):
        reference = "guided4" if method == "exact" else method
        expected = write(reference, net, arch, crop, dest, name, verify=True)
        path = folder/(method+".bin")
        batch = "crops.npy" if method == "pairs" else "batch.npy"
        info = invoke(folder, ["fit", "--model", name, "--policy", "orders",
                               "--search", method, "--file", path, "--inputs", folder,
                               "--calibration-latents", folder/batch,
                               "--library", Path("libquartet.so").resolve(),
                               "--guide-library", Path("orders.so").resolve()])
        assert info["search"] == method and info["calibration"] == "latents"
        assert info["sha256"] == expected["hash"] and info["bytes"] == 524108
        assert path.read_bytes() == (dest/(reference+".bin")).read_bytes()
        output = folder/(method+".png")
        preview = invoke(folder, ["preview", "--model", name, "--file", path,
                                  "--inputs", folder, "--latent", folder/"input.npy",
                                  "--image", output, "--native-library", Path("packet.so").resolve()])
        with Image.open(output) as image:
            assert image.mode == "RGB" and image.size == (512, 512)
        records[method] = dict(file=info, preview=preview, reference=expected["hash"])
        print(method, info["sha256"], flush=True)
    assert len({r["file"]["input_sha256"] for r in records.values()}) == 1
    assert len(list(folder.glob("*.pth"))) == 1 and not list(folder.glob("*.jpg"))
    (dest/"cli.json").write_text(json.dumps(records, allow_nan=False)+"\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:4]))
