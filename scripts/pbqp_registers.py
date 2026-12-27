"""Compare allocations on every XNNPACK FP32 FMA3 broadcast C microkernel."""

import argparse
import ctypes
import hashlib
import json
import random
import re
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np

TARGET = "6323538cd8ac1e27dc3436eb1e4aa829ffe32525"
MATCH = re.compile(r"f32-gemm-(\d+)x(\d+)-minmax-fma3-broadcast\.c")
ALLOCATORS = ("greedy", "pbqp")


def run(*args, cwd=None):
    return subprocess.check_output(args, cwd=cwd, text=True)


def prepare_kernel(source, root, work, m, n, isa, cpu):
    driver = work / "driver.c"
    driver.write_text(f"""
#include <stddef.h>
extern void xnn_f32_gemm_minmax_ukernel_{m}x{n}__{isa}_broadcast(
    size_t, size_t, size_t, const void *, size_t, const void *, void *,
    size_t, size_t, const void *);
void measure(size_t count, size_t mr, size_t nc, size_t kc, const void *a,
             size_t sa, const void *w, void *c, size_t sc, size_t sn, const void *p) {{
    for (size_t i = 0; i < count; ++i)
        xnn_f32_gemm_minmax_ukernel_{m}x{n}__{isa}_broadcast(
            mr, nc, kc, a, sa, w, c, sc, sn, p);
}}
""")
    ir = work / "kernel.ll"
    run("clang-18", "-S", "-emit-llvm", "-O3", f"-march={cpu}", "-DNDEBUG",
        "-I", root, "-I", root / "include", source, "-o", ir)
    return driver, ir


def compile_kernel(source, root, work, llc, dump, m, n, isa='fma3', cpu='haswell'):
    driver, ir = prepare_kernel(source, root, work, m, n, isa, cpu)
    result = {"ir": hashlib.sha256(ir.read_bytes()).hexdigest()}
    for allocator in ALLOCATORS:
        command = [llc, "-O3", f"-mcpu={cpu}", "-relocation-model=pic",
                   "-regalloc=" + allocator, "-verify-machineinstrs"]
        if dump:
            command.append("-enable-new-pm=false")
            if allocator == "pbqp":
                command.append("-pbqp-dump-graphs")
        asm = work / (allocator + ".s")
        run(*command, ir, "-o", asm, cwd=work)
        code = asm.read_text()
        shared = work / (allocator + ".so")
        link_input = asm
        if dump:
            # Older assemblers cannot read every directive of a newer backend.
            link_input = work / (allocator + ".o")
            obj_options = [s for s in command if s != "-pbqp-dump-graphs"]
            run(*obj_options, "-filetype=obj", ir, "-o", link_input, cwd=work)
        run("clang-18", "-O3", "-shared", "-fPIC", driver, link_input, "-o", shared)
        result[allocator] = {
            "spill_sites": len(re.findall(r"\b(?:Folded )?Spill\b", code)),
            "reload_sites": len(re.findall(r"\b(?:Folded )?Reload\b", code)),
            "asm": hashlib.sha256(asm.read_bytes()).hexdigest(),
        }
    if dump:
        graphs = sorted(work.glob("*.pbqpgraph"))
        assert graphs
        result["graphs"] = [graph_shape(p) for p in graphs]
    return result


def graph_shape(path):
    vertices = {}
    for line in path.read_text().splitlines():
        if match := re.match(r"(\d+) \(.*?\): \[", line):
            vertices[int(match[1])] = 0
        elif match := re.match(r"(\d+) .*? rows / (\d+) .*? cols:", line):
            for i in map(int, match.groups()):
                vertices[i] += 1
    assert vertices
    return {"name": path.name, "nodes": len(vertices), "edges": sum(vertices.values()) // 2,
            "initial_degree": [sum(min(3, d) == i for d in vertices.values())
                               for i in range(4)]}


def benchmark(work, m, n, result, allocators=ALLOCATORS, rounds=21, k=128, calls=1000):
    # Small integers keep the reference and FMA dot products exactly representable.
    rng = np.random.default_rng(m * 100 + n)
    a = rng.integers(-4, 5, size=(m, k)).astype(np.float32)
    raw = np.empty((k + 1) * n + 16, np.float32)
    offset = (-raw.ctypes.data % 64) // 4
    w = raw[offset:offset+(k+1)*n].reshape(k+1, n)
    w[:] = rng.integers(-4, 5, size=w.shape)
    limits = np.array([-1000, 1000], np.float32)
    reference = (a @ w[1:] + w[0]).clip(*limits)
    out = np.empty_like(reference)
    functions = {}
    ptr, size = ctypes.c_void_p, ctypes.c_size_t
    args = (m, n, 4*k, a.ctypes.data, 4*k, w.ctypes.data, out.ctypes.data,
            4*n, 4*n, limits.ctypes.data)
    for allocator in allocators:
        library = ctypes.CDLL(str(work / (allocator + ".so")))
        f = library.measure
        f.argtypes = [size, size, size, size, ptr, size, ptr, ptr, size, size, ptr]
        f.restype = None
        out.fill(np.nan)
        f(1, *args)
        np.testing.assert_array_equal(out, reference)
        functions[allocator] = f
        result[allocator]["times_ns"] = []
    order = list(allocators)
    shuffle = random.Random(2027)
    for r in range(rounds + 3):
        shuffle.shuffle(order)
        for key in order:
            f = functions[key]
            start = time.perf_counter_ns()
            f(calls, *args)
            elapsed = time.perf_counter_ns() - start
            if r >= 3:
                result[key]["times_ns"].append(elapsed)
    for key in allocators:
        result[key]["median_ns"] = statistics.median(result[key]["times_ns"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llc", default="llc-18")
    parser.add_argument("--dump", action="store_true")
    args = parser.parse_args()
    root = Path("xnnpack").resolve()
    assert run("git", "rev-parse", "HEAD", cwd=root).strip() == TARGET
    sources = root / "src/f32-gemm/gen"
    results = {"host": run("lscpu"), "source": TARGET, "compiler": run("clang-18", "--version"),
               "backend": run(args.llc, "--version"), "kernels": {}}
    for path in sorted(sources.glob("*.c")):
        if not (match := MATCH.fullmatch(path.name)):
            continue
        m, n = map(int, match.groups())
        work = Path("work", path.stem).resolve()
        work.mkdir(parents=True)
        record = compile_kernel(path, root, work, args.llc, args.dump, m, n)
        benchmark(work, m, n, record)
        results["kernels"][path.name] = record
    assert len(results["kernels"]) == 13
    Path("out").mkdir(exist_ok=True)
    Path("out/registers.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
