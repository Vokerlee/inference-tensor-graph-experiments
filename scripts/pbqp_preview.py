"""Fit and reload a portable mixed decoder. The reader needs no original weights."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch

from pbqp_packet import MODELS, load_packet


def architecture(inputs, name=None):
    from pbqp_decoder import CALIBRATION

    root = Path(__file__).resolve().parents[1]
    manifest = root/"reports/statistics/2026-12-27-pbqp-sat/capture/manifest.json"
    hashes = json.loads(manifest.read_text())
    source = inputs/"taesd.py"
    paths = [source]
    if name:
        paths.extend(inputs/p for p in CALIBRATION.split())
        paths.extend(inputs/f"{name}_{side}.pth" for side in ("encoder", "decoder"))
    for path in paths:
        if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[path.name]:
            raise ValueError(f"unexpected contents in {path}")
    spec = importlib.util.spec_from_file_location("taesd", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def export(net, block, latent, name, path, select, statistics=None):
    from pbqp_feedback import fit_layer
    from pbqp_mask_flow import moments
    from pbqp_packet import write_packet
    from pbqp_packet_eval import calibrate

    def choose(program, layer, dense, current, skip, pos, domain, sweeps, solver):
        return fit_layer("block", program, layer, dense, current, skip, pos, domain,
                         sweeps, select, statistics=statistics or moments)

    start = time.perf_counter_ns()
    filters, rows, expected = calibrate(net, latent, block, "hybrid", 1, choose)
    write_packet(path, name, "hybrid", net.decoder, block, filters)
    elapsed = time.perf_counter_ns()-start
    return expected, dict(bytes=path.stat().st_size, export_ns=elapsed,
                          sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                          factors_ns=sum(r["factor_ns"] for r in rows),
                          selection_ns=sum(r["search_ns"] for r in rows))


def fit(args):
    from pbqp_decoder import CALIBRATION, inputs
    from pbqp_direct import SelectCodes

    statistics = None
    if args.statistics != "patch":
        from pbqp_correlations import batched, correlated

        statistics = correlated if args.statistics == "reuse" else batched
    module = architecture(args.inputs, args.model)
    net = module.TAESD(str(args.inputs/f"{args.model}_encoder.pth"),
                       str(args.inputs/f"{args.model}_decoder.pth")).eval()
    latent = net.encoder(inputs(args.inputs, CALIBRATION))
    expected, info = export(net, module.Block, latent, args.model, args.file,
                            SelectCodes(args.library, threads=args.threads), statistics)
    restored = load_packet(args.file, module, args.model)
    if not torch.equal(restored(latent), expected):
        raise RuntimeError("decoder changed during serialization")
    print(json.dumps(info))


def preview(args):
    module = architecture(args.inputs)
    z = np.load(args.latent, allow_pickle=False)
    if z.shape == (16, 64, 64):
        z = z[None]
    if z.shape != (1, 16, 64, 64) or z.dtype not in (np.float16, np.float32):
        raise ValueError("expected one 16 by 64 by 64 floating-point latent")
    if not np.isfinite(z).all():
        raise ValueError("latent contains non-finite elements")
    decoder = load_packet(args.file, module, args.model)
    x = decoder(torch.from_numpy(z.astype(np.float32))).clamp(0, 1)
    if not torch.isfinite(x).all():
        raise ValueError("decoder returned non-finite pixels")
    rgb = x[0].permute(1, 2, 0).mul(255).round().byte().numpy()
    Image.fromarray(rgb).save(args.image, format="PNG")
    print(json.dumps(dict(width=int(rgb.shape[1]), height=int(rgb.shape[0]),
                          rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest())))


def options(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--model", choices=MODELS, required=True)
    common.add_argument("--inputs", type=Path, required=True)
    common.add_argument("--file", type=Path, required=True)
    common.add_argument("--threads", type=int, default=4, choices=range(1, 65), metavar="N")
    commands = parser.add_subparsers(dest="command", required=True)
    writer = commands.add_parser("fit", parents=[common])
    writer.add_argument("--statistics", choices=("patch", "batch", "reuse"), default="patch",
                        help="per-image patches, batched patches or corrected relative products")
    writer.add_argument("--library", type=Path, required=True)
    reader = commands.add_parser("preview", parents=[common])
    reader.add_argument("--latent", type=Path, required=True)
    reader.add_argument("--image", type=Path, required=True)
    args = parser.parse_args(argv)
    dest = args.file if args.command == "fit" else args.image
    if dest.exists():
        parser.error(f"output already exists: {dest}")
    return args


@torch.inference_mode()
def main(argv):
    args = options(argv)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.command == "fit":
        fit(args)
    else:
        preview(args)


if __name__ == "__main__":
    main(sys.argv[1:])
