"""Fit and reload a portable decoder. The reader needs no original weights."""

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


def architecture(inputs, name=None, *, decoder_only=False):
    from pbqp_decoder import CALIBRATION

    root = Path(__file__).resolve().parents[1]
    manifest = root/"reports/statistics/2026-12-27-pbqp-sat/capture/manifest.json"
    hashes = json.loads(manifest.read_text())
    source = inputs/"taesd.py"
    paths = [source]
    if name:
        paths.append(inputs/f"{name}_decoder.pth")
        if not decoder_only:
            paths.extend(inputs/p for p in CALIBRATION.split())
            paths.append(inputs/f"{name}_encoder.pth")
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


def fit_application(args, net, block, latent):
    """Run the selected writer with only the requested local libraries."""
    if args.policy == "orders" and args.library:
        from concurrent.futures import ThreadPoolExecutor

        from pbqp_direct import SelectCodes

        choose = SelectCodes(args.library, method="ball", threads=1)
        with ThreadPoolExecutor(max_workers=args.threads, initializer=torch.set_num_threads,
                                initargs=(1,)) as pool:
            return write_joint(args, net, block, latent, choose, pool)
    return write_joint(args, net, block, latent)


def write_joint(args, net, block, latent, direct=None, pool=None):
    from functools import partial

    from pbqp_packet import write_packet
    from pbqp_packet_eval import calibrate

    if args.policy == "switches":
        from pbqp_tap_search import fit_switches
        domain, method = "adaptive", partial(fit_switches, "joint")
    elif args.policy == "upgrades":
        from pbqp_budget_search import fit_budget
        domain, method = "budget", partial(fit_budget, "joint")
    else:
        from pbqp_recombine import fit as combine, improve
        from pbqp_squares import embed, guided

        def plan(codes, steps, gram, cross, tables, probe):
            if args.search != "exact":
                return improve(tables, args.search, args.threads, args.guide_library)
            guide = embed(codes, steps, gram, cross, tables)
            return guided(tables, guide, args.threads, library=args.guide_library)

        domain, method = "ball", partial(combine, args.search, probes=[], planner=plan,
                                         library=args.guide_library, pool=pool,
                                         audit=direct is None)

    def choose(program, layer, dense, current, skip, pos, domain, sweeps, solver):
        request = direct if direct is not None else partial(solver, workers=args.threads)
        program = args.library if direct is not None else args.solver.resolve()
        return method(program, layer, dense, current, skip, pos,
                      domain, sweeps, request)

    start = time.perf_counter_ns()
    filters, _, expected = calibrate(net, latent, block, domain, 1, choose)
    write_packet(args.file, args.model, domain, net.decoder, block, filters)
    elapsed = time.perf_counter_ns()-start
    return expected, dict(bytes=args.file.stat().st_size, export_ns=elapsed,
                          sha256=hashlib.sha256(args.file.read_bytes()).hexdigest())


class PackOnce(torch.nn.Module):
    """The first actual input supplies oneDNN's shape. Keep only the packed operator."""

    def __init__(self, layer, signed, library):
        super().__init__()
        self.layer = layer
        self.signed = signed
        self.library = library
        self.operator = None

    def forward(self, x):
        if self.operator is None:
            from pbqp_lattice import byte_grid
            from pbqp_native_runtime import OneDNN

            count, quantized = byte_grid(self.layer.weight, 63)
            if count != 64:
                raise ValueError("the file needs a different grid for native execution")
            self.operator = OneDNN(self.layer, self.signed, list(x.shape), self.library,
                                   63, quantized)
            self.layer = None
        return self.operator(x)


def read_native(path, module, model, library):
    """Use the verified row grid without an auxiliary floating-point forward pass."""
    import ctypes
    from pbqp_packet import RoundedConv

    lib = ctypes.CDLL(str(library.resolve()))
    lib.quantize_input.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                                   ctypes.c_int, ctypes.c_int]
    lib.quantize_input.restype = ctypes.c_float
    decoder = load_packet(path, module, model)
    sites = [(parent, i, child) for parent in decoder.modules()
             if isinstance(parent, torch.nn.Sequential)
             for i, child in enumerate(parent) if isinstance(child, RoundedConv)]
    if len(sites) != 33:
        raise ValueError("expected 33 inner convolutions")
    for parent, i, child in sites:
        parent[i] = PackOnce(child.layer, not child.unsigned, lib)
    return decoder.to(memory_format=torch.channels_last).eval()


def fit(args):
    from pbqp_decoder import CALIBRATION, inputs
    from pbqp_direct import SelectCodes

    statistics = None
    if args.statistics != "patch":
        from pbqp_correlations import batched, correlated

        statistics = correlated if args.statistics == "reuse" else batched
    supplied = args.calibration_latents is not None
    module = architecture(args.inputs, args.model, decoder_only=supplied)
    encoder = None if supplied else str(args.inputs/f"{args.model}_encoder.pth")
    net = module.TAESD(encoder, str(args.inputs/f"{args.model}_decoder.pth")).eval()
    if supplied:
        samples = np.load(args.calibration_latents, allow_pickle=False)
        if samples.shape not in ((8, 16, 16, 16), (8, 16, 64, 64)):
            raise ValueError("use eight 16-channel latent tensors of size 16x16 or 64x64")
        if samples.dtype not in (np.float16, np.float32) or not np.isfinite(samples).all():
            raise ValueError("use finite FP16 or FP32 latent tensors")
        if samples.shape[-1] == 64:
            samples = samples[:, :, 24:40, 24:40]
        latent = torch.from_numpy(np.ascontiguousarray(samples, dtype=np.float32))
    else:
        latent = net.encoder(inputs(args.inputs, CALIBRATION))
    if args.policy == "mixed":
        expected, info = export(net, module.Block, latent, args.model, args.file,
                                SelectCodes(args.library, threads=args.threads), statistics)
    else:
        expected, info = fit_application(args, net, module.Block, latent)
    info["policy"] = args.policy
    if args.policy == "orders":
        info["search"] = args.search
        info["calibration"] = "latents" if supplied else "photos"
        info["input_sha256"] = hashlib.sha256(latent.contiguous().numpy().tobytes()).hexdigest()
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
    latent = torch.from_numpy(z.astype(np.float32))
    if args.native_library:
        decoder = read_native(args.file, module, args.model, args.native_library)
        latent = latent.contiguous(memory_format=torch.channels_last)
    else:
        decoder = load_packet(args.file, module, args.model)
    x = decoder(latent).clamp(0, 1)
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
    writer.add_argument("--policy", choices=("mixed", "switches", "upgrades", "orders"),
                        default="mixed", help="use one mixed pass or a joint PBQP rule")
    writer.add_argument("--statistics", choices=("patch", "batch", "reuse"),
                        help="per-image patches, batched patches or corrected relative products")
    writer.add_argument("--library", type=Path, help="code selection library for mixed or concurrent orders")
    writer.add_argument("--solver", type=Path, help="code selection executable for joint policies")
    writer.add_argument("--search", choices=("exact", "pairs", "descent"),
                        help="orders policy search method (default: exact)")
    writer.add_argument("--calibration-latents", type=Path,
                        help="orders policy input batch in .npy format instead of encoded photos")
    writer.add_argument("--guide-library", type=Path, help="orders policy residual search library")
    reader = commands.add_parser("preview", parents=[common])
    reader.add_argument("--latent", type=Path, required=True)
    reader.add_argument("--image", type=Path, required=True)
    reader.add_argument("--native-library", type=Path, help="enable oneDNN with this input quantizer")
    args = parser.parse_args(argv)
    if args.command == "fit":
        if args.policy == "orders":
            args.search = args.search or "exact"
        elif args.calibration_latents is not None or args.search is not None:
            parser.error("--search and --calibration-latents require --policy orders")
        if args.policy == "mixed":
            if args.library is None or args.solver or args.guide_library:
                parser.error("mixed requires --library only")
            args.statistics = args.statistics or "patch"
        else:
            if args.policy == "orders":
                if bool(args.solver) == bool(args.library):
                    parser.error("orders requires exactly one of --solver or --library")
                if args.threads > 4:
                    parser.error("orders supports up to four workers")
            elif args.solver is None or args.library:
                parser.error("switches and upgrades require --solver only")
            if args.statistics not in (None, "reuse"):
                parser.error("joint policies use --statistics reuse")
            if (args.policy == "orders") != bool(args.guide_library):
                parser.error("--guide-library is required only for orders")
            args.statistics = "reuse"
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
