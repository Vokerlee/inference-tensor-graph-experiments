"""Verify scheduling constraints from unchanged IR on the full FMA3 family."""

import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import random
import re
import subprocess
import time

import numpy as np

from pbqp_codegen import PATTERN
from pbqp_registers import TARGET, benchmark, prepare_kernel, run
from pbqp_repair import options, ratios
from pbqp_schedule import compile_variant


CPU = "haswell"
ORDER = "-x86-order-fma-broadcasts"
REPORT = "-x86-report-fma-broadcasts"
METHODS = ("pbqp", "greedy", "both")


def verify_tails(work, m, n, keys):
    """Check all legal m,n tails for three inner dimensions, including padding."""
    rng = np.random.default_rng(m*100+n)
    size, ptr = ctypes.c_size_t, ctypes.c_void_p
    functions = {}
    for key in keys:
        fun = ctypes.CDLL(str(work / (key+".so"))).measure
        fun.argtypes = [size, size, size, size, ptr, size, ptr, ptr, size, size, ptr]
        fun.restype = None
        functions[key] = fun

    checks = 0
    limits = np.array([-.75, .875], np.float32)
    for k in (1, 13, 127):
        # A and W are not integers. Include aligned storage and a full packed
        # row even if just one output column remains in this invocation.
        a = rng.uniform(-1, 1, (m, k)).astype(np.float32)
        raw = np.empty((k+1)*n+16, np.float32)
        offset = (-raw.ctypes.data % 64)//4
        w = raw[offset:offset+(k+1)*n].reshape(k+1, n)
        w[:] = rng.uniform(-1, 1, w.shape)
        exact = a.astype(float) @ w[1:].astype(float)+w[0]
        expected = np.clip(exact, *limits)
        stride = n+5
        for rows in range(1, m+1):
            for cols in range(1, n+1):
                baseline = None
                for fun in functions.values():
                    output = np.full((m+1, stride), -123., dtype=np.float32)
                    fun(1, rows, cols, 4*k, a.ctypes.data, 4*k, w.ctypes.data,
                        output.ctypes.data, 4*stride, 4*n, limits.ctypes.data)
                    if baseline is None:
                        assert (output[rows:] == -123.).all() and (output[:, cols:] == -123.).all()
                        np.testing.assert_allclose(output[:rows, :cols], expected[:rows, :cols],
                                                   atol=2e-5, rtol=2e-5)
                        baseline = output
                    else:
                        np.testing.assert_array_equal(output.view(np.uint32), baseline.view(np.uint32))
                checks += 1
    return checks


def scheduling(llc, work, ir, method, enabled):
    flags = [ORDER] if enabled else []
    cmd = [*options(llc, method, CPU), *flags, REPORT, "-verify-machineinstrs",
           "-stop-after=machine-scheduler", ir, "-o", "schedule.mir"]
    probe = subprocess.run(cmd, cwd=work, text=True, capture_output=True)
    if probe.returncode:
        raise RuntimeError(probe.stderr[-2000:])
    changes = [list(map(int, line.split()[1:])) for line in probe.stderr.splitlines()
               if line.startswith("FMA-ORDER ")]
    mir = (work / "schedule.mir").read_text()
    opcodes = re.findall(r"\b(?:VBROADCASTSSYrm|VFMADD231PSYr|VMOVAPSYrm)\b", mir)
    return dict(changes=changes, order=opcodes)


def compile_cost(work, llc, ir):
    """End-to-end host cost including process creation. Never time a diagnostic dump."""
    records = {key: [] for key in ("pbqp", "greedy", "both", "ordered_pbqp",
                                   "ordered_greedy", "ordered_both")}
    rng = random.Random(72)
    for repeat in range(17):
        order = list(records)
        rng.shuffle(order)
        for key in order:
            flags = [ORDER] if key.startswith("ordered_") else []
            command = [*options(llc, key.removeprefix("ordered_"), CPU), *flags,
                       "-filetype=obj", ir, "-o", "timed.o"]
            start = time.perf_counter_ns()
            subprocess.run(command, cwd=work, check=True, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL)
            elapsed = time.perf_counter_ns()-start
            assert (work / "timed.o").read_bytes() == (work / (key+".o")).read_bytes()
            if repeat >= 2:
                records[key].append(elapsed)
    return records


def measure(work, rows, cols, specs):
    times = {}
    for length in (32, 128, 512):
        trial = {k: {} for k in specs}
        calls = 1000 if length <= 128 else 250
        benchmark(work, rows, cols, trial, tuple(specs), 41, k=length, calls=calls)
        for k in trial:
            for base in METHODS:
                trial[k][base] = ratios(trial, base, k)
        times[length] = dict(calls=calls, trial=trial)
    return times


def main(llc):
    root = Path("xnnpack").resolve()
    assert run("git", "rev-parse", "HEAD", cwd=root).strip() == TARGET
    dest = Path("out")
    dest.mkdir(exist_ok=True)
    records = {}
    for path in sorted((root / "src/f32-gemm/gen").glob("*.c")):
        m = PATTERN.fullmatch(path.name)
        if not m or m[3] != "fma3":
            continue
        rows, cols = int(m[1]), int(m[2])
        work = Path("work", path.stem).resolve()
        work.mkdir(parents=True)
        driver, ir = prepare_kernel(path, root, work, rows, cols, "fma3", CPU)
        specs = {}
        for method in METHODS:
            for enabled in (False, True):
                key = "ordered_"+method if enabled else method
                flags = [ORDER] if enabled else []
                specs[key] = compile_variant(work, llc, driver, ir, CPU, key, flags, method)
                sched = scheduling(llc, work, ir, method, enabled)
                specs[key].update(sched)
                if not sched["changes"]:
                    assert specs[key]["obj"] == specs[method]["obj"]
        changes = {key: s["changes"] for key, s in specs.items() if s["changes"]}
        print(path.name, changes, flush=True)
        tails = verify_tails(work, rows, cols, specs)
        timings = measure(work, rows, cols, specs) if changes else {}
        compile_ns = compile_cost(work, llc, ir) if changes else {}
        records[path.name] = dict(ir=hashlib.sha256(ir.read_bytes()).hexdigest(),
                                  tails=tails, triggered=bool(changes), results=specs,
                                  timings=timings, compile_ns=compile_ns)
    assert len(records) == 13
    result = dict(host=run("lscpu"), backend=run(llc, "--version"), records=records)
    (dest / "mutation.json").write_text(json.dumps(result)+"\n")
    assert any(r["triggered"] for r in records.values()), "no order constraint inserted"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llc", required=True, type=Path)
    args = parser.parse_args()
    main(args.llc.resolve())
