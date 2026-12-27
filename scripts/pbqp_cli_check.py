"""Exercise the file interface in fresh processes without the training checkpoints."""

import ctypes
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from PIL import Image, ImageOps
import torch

from pbqp_expand import prepared
from pbqp_filter_runtime import configure
from pbqp_packet import load_packet
from pbqp_preview import PackOnce, architecture, read_native


def invoke(cwd, arguments):
    tool = Path(__file__).with_name("pbqp_preview.py").resolve()
    child = subprocess.run([sys.executable, "-B", str(tool), *arguments], cwd=cwd,
                           stdout=subprocess.PIPE, text=True, timeout=300, check=True)
    return json.loads(child.stdout)


def rgb(value):
    return value[0].clamp(0, 1).permute(1, 2, 0).mul(255).round().byte().numpy()


def reference(path, module, name, z, lib):
    decoder, records = prepared(path, module, name, z, lib, 63, True)
    assert all(r["exact_rows"] == 64 for r in records)
    decoder.to(memory_format=torch.channels_last)
    return decoder(z)


def profile(reader, path, module, name, z, native, expected):
    start = time.perf_counter_ns()
    if reader == "native":
        decoder = read_native(path, module, name, native)
    else:
        decoder = load_packet(path, module, name).to(memory_format=torch.channels_last)
    ready = time.perf_counter_ns()
    first = decoder(z)
    stop = time.perf_counter_ns()
    if reader == "native":
        assert torch.equal(first, expected)
        sites = [part for part in decoder.modules() if isinstance(part, PackOnce)]
        assert len(sites) == 33 and all(s.layer is None for s in sites)
    return decoder, dict(load_ns=ready-start, initial_ns=stop-start, warm_ns=[],
                         max_difference=float((first-expected).abs().max()))


@torch.inference_mode()
def main(models, dest, name):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    dest = dest.resolve()
    dest.mkdir(exist_ok=True)
    arch = architecture(models, name)
    net = arch.TAESD(str(models/f"{name}_encoder.pth"), str(models/f"{name}_decoder.pth")).eval()
    with Image.open(models/"building.jpg") as image:
        x = ImageOps.fit(image.convert("RGB"), (512, 512), Image.Resampling.BICUBIC)
        batch = torch.from_numpy(np.array(x)).permute(2, 0, 1).float()[None]/255
    z = net.encoder(batch).contiguous(memory_format=torch.channels_last)
    leaf = dest/"standalone"
    leaf.mkdir()
    (leaf/"taesd.py").write_bytes((models/"taesd.py").read_bytes())
    latent = leaf/"example.npy"
    np.save(latent, z.numpy(), allow_pickle=False)
    native = Path("packet.so").resolve()
    lib = configure("packet")
    lib.quantize_input.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                                   ctypes.c_int, ctypes.c_int]
    lib.quantize_input.restype = ctypes.c_float
    rng = np.random.default_rng(3581)
    records = {}
    for key in ("mixed", "switches", "upgrades", "orders"):
        path = leaf/(key+".bin")
        image = leaf/(key+".png")
        flags = ["--library", Path("libquartet.so").resolve()] if key == "mixed" else [
            "--solver", Path("solve").resolve()]
        if key == "orders":
            flags.extend(["--guide-library", Path("orders.so").resolve()])
        common = ["--model", name, "--file", path]
        info = invoke(leaf, ["fit", *common, "--policy", key, "--inputs", models.resolve(),
                            "--statistics", "reuse", *flags])
        assert info["bytes"] == 524108 and info["policy"] == key
        if key == "orders":
            fast = leaf/"concurrent.bin"
            parallel = invoke(leaf, ["fit", "--model", name, "--policy", key, "--inputs",
                                     models.resolve(), "--file", fast, "--threads", "4",
                                     "--library", Path("libquartet.so").resolve(),
                                     "--guide-library", Path("orders.so").resolve()])
            assert parallel["sha256"] == info["sha256"] and fast.read_bytes() == path.read_bytes()
            info["parallel_export_ns"] = parallel["export_ns"]
        expected = reference(path, arch, name, z, lib)
        output = invoke(leaf, ["preview", *common, "--inputs", leaf, "--latent", latent,
                              "--image", image, "--native-library", native])
        pixels = rgb(expected)
        assert output["rgb_sha256"] == hashlib.sha256(pixels.tobytes()).hexdigest()
        with Image.open(image) as saved:
            np.testing.assert_array_equal(np.array(saved), pixels)
        times = {}
        modules = {}
        for reader in rng.permutation(["native", "expanded"]):
            modules[reader], times[reader] = profile(reader, path, arch, name, z, native, expected)
        for _ in range(7):
            for reader in rng.permutation(list(modules)):
                start = time.perf_counter_ns()
                value = modules[reader](z)
                times[reader]["warm_ns"].append(time.perf_counter_ns()-start)
                if reader == "native":
                    assert torch.equal(expected, value)
        assert not list(leaf.glob("*.pth"))
        records[key] = dict(file=info, output=output, times=times)
        print(key, info["bytes"], output["rgb_sha256"], flush=True)
    (dest/"cli.json").write_text(json.dumps(records, allow_nan=False)+"\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:3]), sys.argv[3])
