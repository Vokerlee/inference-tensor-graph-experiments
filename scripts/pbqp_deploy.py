"""Run an entire TAESD3 decoder with selected XNNPACK kernels from identical IR."""

import argparse
import copy
import ctypes
import hashlib
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from pbqp_decoder import CALIBRATION, inputs
from pbqp_registers import TARGET, prepare_kernel, run
from pbqp_repair import options, ratios


PREAMBLE = """
#include <stddef.h>
#include <math.h>
extern void KERNEL(size_t, size_t, size_t, const void *, size_t, const void *,
                   void *, size_t, size_t, const void *);
void multiply(size_t m, size_t n, size_t k, const float *x,
              const float *w, float *out) {
    const float limits[2] = {-INFINITY, INFINITY};
    for (size_t r = 0; r < m; r += TILE) {
        size_t rows = m-r < TILE ? m-r : TILE;
        KERNEL(rows, n, k*sizeof(float), x+r*k, k*sizeof(float), w, out+r*n,
               n*sizeof(float), 16*sizeof(float), limits);
    }
}
"""


def compile_variants(llc, root, work, stream=False):
    assert run("git", "rev-parse", "HEAD", cwd=root).strip() == TARGET
    gen = root / "src/f32-gemm/gen"
    functions, hashes = {}, {}
    for key, rows, method, ordered in [
        ("c5_greedy", 5, "greedy", False),
        ("c6_greedy", 6, "greedy", False),
        ("c6_pbqp", 6, "pbqp", False),
        ("order_greedy", 6, "greedy", True),
        ("order_pbqp", 6, "pbqp", True),
        ("assembly", 6, "asm", False),
    ]:
        prefix = f"f32-gemm-{rows}x16-minmax-"
        symbol = f"xnn_f32_gemm_minmax_ukernel_{rows}x16__"
        folder = work / key
        folder.mkdir(parents=True)
        obj = folder / "kernel.o"
        if method == "asm":
            source = gen / (prefix+"asm-amd64-fma3-broadcast.S")
            run("clang-18", "-O3", "-c", "-fPIC", "-I", root, "-I", root / "include",
                source, "-o", obj)
            symbol += "asm_amd64_"
        else:
            source = gen / (prefix+"fma3-broadcast.c")
            _, ir = prepare_kernel(source, root, folder, rows, 16, "fma3", "haswell")
            flags = ["-x86-order-fma-broadcasts"] if ordered else []
            run(*options(llc, method), *flags, "-verify-machineinstrs",
                "-filetype=obj", ir, "-o", obj)
        symbol += "fma3_broadcast"
        driver = folder / "call.c"
        driver.write_text(PREAMBLE.replace("KERNEL", symbol).replace("TILE", str(rows)))
        lib = folder / "gemm.so"
        run("clang-18", "-O3", "-fPIC", "-shared", driver, obj, "-o", lib)
        function = ctypes.CDLL(str(lib)).multiply
        function.argtypes = [ctypes.c_size_t]*3 + [ctypes.c_void_p]*3
        function.restype = None
        functions[key] = function
        if stream:
            cfile = Path(__file__).with_name("pbqp_panel.c")
            panel = folder / "panel.so"
            run("clang-18", "-O3", "-march=haswell", "-fPIC", "-shared", cfile, obj,
                "-DKERNEL="+symbol, "-DTILE="+str(rows), "-o", panel)
            convolve = ctypes.CDLL(str(panel)).convolve
            convolve.argtypes = [ctypes.c_size_t]*2 + [ctypes.c_void_p]*3
            convolve.restype = None
            functions["stream_"+key] = convolve
        hashes[key] = dict(object=hashlib.sha256(obj.read_bytes()).hexdigest(),
                           source=hashlib.sha256(source.read_bytes()).hexdigest())
    return functions, hashes


class Packed(torch.nn.Module):
    def __init__(self, layer, function):
        super().__init__()
        self.function = function
        assert layer.kernel_size == (3, 3) and layer.padding == (1, 1)
        assert layer.stride == layer.dilation == (1, 1)
        assert layer.groups == 1 and layer.in_channels == layer.out_channels == 64
        rows = layer.weight.flatten(1)
        bias = layer.bias if layer.bias is not None else torch.zeros(64)
        packed = torch.cat((bias[:, None], rows), dim=1)
        self.w = packed.reshape(4, 16, -1).transpose(1, 2).contiguous()
        assert self.w.data_ptr() % 64 == 0 and self.w.dtype == torch.float32

    def forward(self, x):
        assert len(x) == 1 and x.dtype == torch.float32
        a = F.unfold(x, 3, padding=1).squeeze(0).T.contiguous()
        m, k = a.shape
        y = torch.empty((m, 64), dtype=torch.float32)
        self.function(m, 64, k, a.data_ptr(), self.w.data_ptr(), y.data_ptr())
        return y.T.contiguous().reshape_as(x)


class Streamed(torch.nn.Module):
    """Use one packed panel at a time. Tap-major K changes the summation order."""

    def __init__(self, layer, function):
        super().__init__()
        self.function = function
        assert layer.kernel_size == (3, 3) and layer.padding == (1, 1)
        assert layer.stride == layer.dilation == (1, 1)
        assert layer.groups == 1 and layer.in_channels == layer.out_channels == 64
        rows = layer.weight.permute(0, 2, 3, 1).flatten(1)
        bias = layer.bias if layer.bias is not None else torch.zeros(64)
        packed = torch.cat((bias[:, None], rows), dim=1)
        self.w = packed.reshape(4, 16, -1).transpose(1, 2).contiguous()
        assert self.w.data_ptr() % 64 == 0 and self.w.dtype == torch.float32

    def forward(self, x):
        assert len(x) == 1 and x.dtype == torch.float32 and x.shape[1] == 64
        x = x.contiguous(memory_format=torch.channels_last)
        out = torch.empty_like(x)
        self.function(*x.shape[2:], x.data_ptr(), self.w.data_ptr(), out.data_ptr())
        return out


def replace(block, function, cls, implementation=Packed):
    count = 0
    for layer in block:
        if isinstance(layer, cls):
            for i in range(0, len(layer.conv), 2):
                layer.conv[i] = implementation(layer.conv[i], function)
                count += 1
    assert count == 30
    return block


@torch.inference_mode()
def main(llc, inputs_dir, manifest, dest, stream=False):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    dest.mkdir(exist_ok=True)
    metadata = json.loads(manifest.read_text())
    for path in inputs_dir.iterdir():
        if path.is_file():
            assert hashlib.sha256(path.read_bytes()).hexdigest() == metadata[path.name]
    sys.path.insert(0, str(inputs_dir.resolve()))
    from taesd import TAESD, Block

    functions, hashes = compile_variants(llc.resolve(), Path("xnnpack").resolve(), Path("build").resolve(), stream)
    net = TAESD(str(inputs_dir/"taesd3_encoder.pth"), str(inputs_dir/"taesd3_decoder.pth")).eval()
    latents = [net.encoder(image.contiguous()) for image in inputs(inputs_dir, CALIBRATION).split(1)]
    variants = {"torch": net.decoder}
    if stream:
        variants["torch_nhwc"] = copy.deepcopy(net.decoder).to(memory_format=torch.channels_last)
    for key, func in functions.items():
        streamed = key.startswith("stream_")
        if stream and not streamed and key not in ("c6_pbqp", "order_pbqp"):
            continue
        decoder = copy.deepcopy(net.decoder)
        if streamed:
            decoder.to(memory_format=torch.channels_last)
        variants[key] = replace(decoder, func, Block, Streamed if streamed else Packed)
    records = {key: dict(times_ns=[], maximum=[], mse=[]) for key in variants}
    for x in latents:
        reference = variants["torch"](x)
        fixed = variants["c6_pbqp"](x)
        panel = variants["stream_c6_pbqp"](x) if stream else None
        for key, decoder in variants.items():
            output = decoder(x)
            err = output-reference
            assert output.shape == (1, 3, 128, 128) and torch.isfinite(output).all()
            records[key]["maximum"].append(float(err.abs().max()))
            records[key]["mse"].append(float(err.square().mean()))
            if key.startswith("stream_"):
                torch.testing.assert_close(output, panel, rtol=0, atol=0)
            elif not key.startswith("torch"):
                torch.testing.assert_close(output, fixed, rtol=0, atol=0)
            assert records[key]["maximum"][-1] < .001
    print("verified", {k: max(x["maximum"]) for k, x in records.items()}, flush=True)
    order = list(variants)
    schedule = []
    rng = random.Random(226)
    for rep in range(24):
        rng.shuffle(order)
        schedule.append(order.copy())
        x = latents[rep % len(latents)]
        for key in order:
            start = time.perf_counter_ns()
            output = variants[key](x)
            records[key]["times_ns"].append(time.perf_counter_ns()-start)
    for key, record in records.items():
        record["median_ms"] = float(np.median(record["times_ns"])/1e6)
        record["ratios"] = {ref: ratios(records, ref, key) for ref in records}
        print(key, record["median_ms"], flush=True)
    summary = dict(records=records, schedule=schedule, host=run("lscpu"),
                   torch=torch.__version__, backend=run(llc, "--version"), hashes=hashes,
                   inputs=CALIBRATION.split(), threads=torch.get_num_threads())
    (dest / "replay.json").write_text(json.dumps(summary, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("llc", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--stream", action="store_true")
    args = parser.parse_args()
    main(args.llc, args.inputs, args.manifest, args.out, args.stream)
